#!/usr/bin/env python3
"""
Gemma-4-E2B 1-Seed Chooser-Head Repair Pilot (Independent-Lineage Replication)
==============================================================================
Authority: Author Notes 2026-12-06 ~15:20 PT, ~15:30 PT (primary cell locked),
           and ~19:45 PT Item 1e (explicit WORSE label) & Item 6 (queue order).

Independent lineage test (NOT Qwen3): google/gemma-4-E2B
  snapshot 433813a669639fd7eaa83155828e9000ed357d53 (offline, local_files_only=True).
  Text config: 35L, d=1536, 8Q/1KV, head_dim=256 (sliding), global_head_dim=512 (full),
  full_attention=[4, 9, 14, 19, 24, 29, 34], num_kv_shared_layers=20 (L15..L34 share KV
  from donor L14 for full_attention), attention_k_eq_v=False, attention_bias=False,
  sliding_window=512, final_logit_softcapping=30.0, native BOS id=2, pad_id=0.

Arms (1 seed s101, descriptive pilot; 3-seed follow-up only if Q_only lift >= +0.10):
  - Q_only       : {L24H3, L29H1, L29H0} Q-rows (3 x 512 x 1536 = 2,359,296 params)
  - Q_plus_L14K  : {L24H3, L29H1, L29H0} Q-rows + donor L14 K-row (1 x 512 x 1536)
                   = 3,145,728 params (MQA shared across full_attention L14,19,24,29,34)
  - CTRL_Q_only  : {L24H0, L29H5, L29H6} Q-rows (2,359,296 params; matched full_attn
                   layers (24,29,29), disjoint from all either-val >= 0.30 heads)

Recipe (mirroring Qwen3-0.6B chooser_retrain TASK + top-32 KL anchor):
  - Train set: SEED_REPAIR_TRAIN=20261223 (N=8,000 2-assign, exact 1.0 epoch = 500 x 16)
  - KL anchor: retokenized train_local passages from live_sync_frames_pack.npz
               (decoded via Qwen3 tokenizer, re-encoded with Gemma-4 + native BOS,
                truncated to KL_MAX_LEN=256), lambda_kl=1.0, top_k=32, eff_bs=8
  - Optimizer: AdamW(lr=3e-4, wd=0.01), 30 linear warmup -> cosine decay to 0.1*lr,
               grad_clip=1.0, 500 steps, single model copy (patch toggle OFF for ref).

Primary cell (locked ~15:30 PT): screen 3a (20261246) python_assign_not_recent (n=160).
Verdict (exhaustive, incl. explicit WORSE per ~19:45 PT 1e; checked on Q_only):
  - WORSE                     : lift < -0.05 OR dWT2 > +0.05
  - REPAIR_REPLICATES_IN_GEMMA: lift >= +0.20 AND (Q_only - CTRL) >= +0.15 AND dWT2 <= +0.01
  - NO_REPLICATION            : lift < +0.05
  - PARTIAL                   : otherwise
Prediction logged before running: REPAIR_REPLICATES_IN_GEMMA.

Zero prompt/completion text is stored in the output JSON.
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
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

SCRIPT_DIR = Path(__file__).resolve().parent
V4_DIR = SCRIPT_DIR.parent / "v4_reasoning_unlock"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_5model_forward_bundle_cuda as fb_mod  # noqa: E402
import run_exploratory_boundary_cuda as bnd_mod  # noqa: E402
import run_exploratory_clean_wording_and_hint_cuda as cw_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_open_book_cuda as ob_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402
import run_exploratory_selective_repair_part1_cuda as sr1_mod  # noqa: E402

GEMMA_E2B_REV = "433813a669639fd7eaa83155828e9000ed357d53"
QWEN_06B_REV = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"

TARGET_HEADS: tuple[tuple[int, int], ...] = ((24, 3), (29, 1), (29, 0))
CTRL_HEADS: tuple[tuple[int, int], ...] = ((24, 0), (29, 5), (29, 6))
INSPECT_EXTRA_HEADS: tuple[tuple[int, int], ...] = ((29, 2), (19, 6), (19, 1))
DONOR_K_LAYER = 14
GLOBAL_HEAD_DIM = 512
D_MODEL = 1536

TRAIN_SEED = 101
SEED_KL_SAMPLE = 20261298   # first unused disjoint seed (>= 20261298)
SEED_BOOT = 20261299
N_BOOT = 4000

STEPS = 500
WARMUP = 30
LR = 3e-4
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
LAMBDA_KL = 1.0
KL_TOP_K = 32
LOOKUP_MB = 8
KL_MB = 4
GRAD_ACCUM = 2              # eff_bs = 16 lookup + 8 KL passages / step (500*16 = 8,000 = 1.0 epoch)
KL_MAX_LEN = 256
KL_POOL_TRAIN_N = 4500      # >= 500 * 8 = 4,000 unique retokenized passages
KL_DEV_N = 128
WT2_MAX_CHUNKS = 32
WT2_SEQ_LEN = 512
VOCAB_CHUNK = 32768

DEFAULT_OUT = V4_DIR / "exploratory_gemma4_e2b_repair_pilot_report.json"


def default_data_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "dreamer_data_backup" / "data"


def default_ckpt_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "gemma4_e2b_repair_pilot"


def default_hf_hub() -> Path:
    return Path.home() / ".cache" / "huggingface" / "hub"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def decide_gemma_pilot_verdict(
    acc_unt: float,
    acc_arm: float,
    acc_ctrl: float,
    d_wt2: float,
) -> dict[str, Any]:
    """Exhaustive verdict rule incl. explicit WORSE label (~19:45 PT Item 1e)."""
    lift = float(acc_arm - acc_unt)
    vs_ctrl = float(acc_arm - acc_ctrl)
    if lift < -0.05 or d_wt2 > 0.05:
        label = "WORSE"
    elif lift >= 0.20 and vs_ctrl >= 0.15 and d_wt2 <= 0.01:
        label = "REPAIR_REPLICATES_IN_GEMMA"
    elif lift < 0.05:
        label = "NO_REPLICATION"
    else:
        label = "PARTIAL"
    return {
        "label": label,
        "prediction": "REPAIR_REPLICATES_IN_GEMMA",
        "primary_cell": "s3a:python_assign_not_recent",
        "acc_untouched": round(float(acc_unt), 5),
        "acc_arm": round(float(acc_arm), 5),
        "acc_ctrl": round(float(acc_ctrl), 5),
        "lift_vs_unt": round(lift, 5),
        "diff_vs_ctrl": round(vs_ctrl, 5),
        "d_wt2_nll": round(float(d_wt2), 6),
        "trigger_3seed_ge_010": bool(lift >= 0.10 and d_wt2 <= 0.05),
    }


def apply_softcap(x: Any, softcap: float | None) -> Any:
    import torch
    if softcap is not None and softcap > 0.0:
        cap = float(softcap)
        return torch.tanh(x / cap) * cap
    return x


def retokenize_kl_passages(
    pack_path: Path,
    qtok: Any,
    gtok: Any,
    n_train: int,
    n_dev: int,
    max_len: int,
    seed: int,
) -> tuple[list[list[int]], list[list[int]], dict[str, Any]]:
    """Decode Qwen3 passages from live_sync_frames_pack.npz and re-encode with Gemma-4 + native BOS."""
    npz = np.load(pack_path, allow_pickle=True)
    ids_flat = npz["ids_flat"]
    ids_off = npz["ids_off"]
    train_local = npz["train_local"]
    dev_local = npz["dev_local"]

    rng = np.random.default_rng(seed)
    tr_pick = rng.choice(train_local, size=min(n_train, len(train_local)), replace=False).tolist()
    dv_pick = dev_local[: min(n_dev, len(dev_local))].tolist()

    bos_id = int(gtok.bos_token_id)

    def _conv(rows: list[int]) -> list[list[int]]:
        out: list[list[int]] = []
        for r in rows:
            s0 = int(ids_off[int(r)])
            s1 = int(ids_off[int(r) + 1])
            q_ids = ids_flat[s0:s1].tolist()
            txt = qtok.decode(q_ids, skip_special_tokens=True)
            g_ids = gtok.encode(txt, add_special_tokens=True)
            if not g_ids or g_ids[0] != bos_id:
                g_ids = [bos_id] + g_ids
            if len(g_ids) > max_len:
                g_ids = g_ids[:max_len]
            if len(g_ids) >= 16:
                out.append(g_ids)
        return out

    tr_seqs = _conv(tr_pick)
    dv_seqs = _conv(dv_pick)

    h = hashlib.sha256()
    for seq in tr_seqs:
        h.update(np.asarray(seq, dtype=np.int32).tobytes())
    meta = {
        "n_train_seqs": len(tr_seqs),
        "n_dev_seqs": len(dv_seqs),
        "max_len": int(max_len),
        "seed": int(seed),
        "train_median_len": float(np.median([len(s) for s in tr_seqs])),
        "dev_median_len": float(np.median([len(s) for s in dv_seqs])),
        "train_ids_sha256": h.hexdigest(),
    }
    return tr_seqs, dv_seqs, meta


def encode_with_bos(gtok: Any, text: str) -> list[int]:
    ids = gtok.encode(text, add_special_tokens=True)
    bos_id = int(gtok.bos_token_id)
    assert len(ids) > 0 and ids[0] == bos_id, f"Expected native BOS {bos_id}, got {ids[:2]}"
    return ids


def set_gemma_attn_impl(model: Any, impl: str) -> tuple[Any, Any, Any]:
    lm = model.model.language_model
    tc = model.config.get_text_config()
    prev = (
        getattr(model.config, "_attn_implementation", None),
        getattr(tc, "_attn_implementation", None),
        getattr(lm.config, "_attn_implementation", None),
    )
    model.config._attn_implementation = impl
    tc._attn_implementation = impl
    lm.config._attn_implementation = impl
    for ly in lm.layers:
        ly.self_attn.config._attn_implementation = impl
    return prev


@contextmanager
def sparse_gemma_patch(
    lm: Any,
    q_heads: tuple[tuple[int, int], ...],
    include_donor_k: bool,
    device: Any,
):
    """Differentiable sparse fp32 row-delta patch via non-in-place post-hooks on q_proj (& L14 k_proj)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    by_layer: dict[int, list[int]] = {}
    for li, hi in q_heads:
        by_layer.setdefault(int(li), []).append(int(hi))
    for li in by_layer:
        by_layer[li] = sorted(set(by_layer[li]))

    dq: dict[tuple[int, int], nn.Parameter] = {}
    params: list[nn.Parameter] = []
    for li, hs in sorted(by_layer.items()):
        for hi in hs:
            p = nn.Parameter(torch.zeros((GLOBAL_HEAD_DIM, D_MODEL), dtype=torch.float32, device=device))
            dq[(li, hi)] = p
            params.append(p)

    dk_donor: nn.Parameter | None = None
    if include_donor_k:
        dk_donor = nn.Parameter(torch.zeros((GLOBAL_HEAD_DIM, D_MODEL), dtype=torch.float32, device=device))
        params.append(dk_donor)

    state: dict[str, Any] = {
        "enabled": True,
        "dq": dq,
        "dk_donor": dk_donor,
        "params": params,
    }
    hooks = []

    def _mk_q_hook(li: int, hs: list[int]):
        def _post(_mod: Any, args: tuple[Any, ...], out: Any) -> Any:
            if not state["enabled"]:
                return out
            x = args[0]
            chunks = list(out.split(GLOBAL_HEAD_DIM, dim=-1))
            for hi in hs:
                w_d = dq[(li, hi)].to(dtype=x.dtype)
                chunks[hi] = chunks[hi] + F.linear(x, w_d)
            return torch.cat(chunks, dim=-1)
        return _post

    for li, hs in sorted(by_layer.items()):
        hooks.append(lm.layers[li].self_attn.q_proj.register_forward_hook(_mk_q_hook(li, hs)))

    if include_donor_k and dk_donor is not None:
        def _k_post(_mod: Any, args: tuple[Any, ...], out: Any) -> Any:
            if not state["enabled"]:
                return out
            x = args[0]
            return out + F.linear(x, dk_donor.to(dtype=x.dtype))
        hooks.append(lm.layers[DONOR_K_LAYER].self_attn.k_proj.register_forward_hook(_k_post))

    try:
        yield state
    finally:
        for hk in hooks:
            hk.remove()


def snapshot_target_weights(lm: Any) -> dict[str, Any]:
    """Save exact untouched copies of the 3 possibly-modified weight matrices (~26 MB CPU)."""
    return {
        "L24_q": lm.layers[24].self_attn.q_proj.weight.detach().cpu().clone(),
        "L29_q": lm.layers[29].self_attn.q_proj.weight.detach().cpu().clone(),
        "L14_k": lm.layers[DONOR_K_LAYER].self_attn.k_proj.weight.detach().cpu().clone(),
    }


def restore_target_weights(lm: Any, orig_w: dict[str, Any]) -> None:
    import torch
    with torch.no_grad():
        lm.layers[24].self_attn.q_proj.weight.copy_(orig_w["L24_q"].to(lm.layers[24].self_attn.q_proj.weight.device))
        lm.layers[29].self_attn.q_proj.weight.copy_(orig_w["L29_q"].to(lm.layers[29].self_attn.q_proj.weight.device))
        lm.layers[DONOR_K_LAYER].self_attn.k_proj.weight.copy_(orig_w["L14_k"].to(lm.layers[DONOR_K_LAYER].self_attn.k_proj.weight.device))
        assert float((lm.layers[24].self_attn.q_proj.weight.cpu() - orig_w["L24_q"]).abs().max().item()) == 0.0
        assert float((lm.layers[29].self_attn.q_proj.weight.cpu() - orig_w["L29_q"]).abs().max().item()) == 0.0
        assert float((lm.layers[DONOR_K_LAYER].self_attn.k_proj.weight.cpu() - orig_w["L14_k"]).abs().max().item()) == 0.0


def apply_gemma_delta_file(lm: Any, orig_w: dict[str, Any], delta_path: Path) -> dict[str, Any]:
    import torch
    restore_target_weights(lm, orig_w)
    payload = torch.load(delta_path, map_location="cpu", weights_only=True)
    n_params = 0
    l2_sq = 0.0
    with torch.no_grad():
        for k, d_t in payload["dq"].items():
            li, hi = (int(x) for x in k.split(":"))
            w = lm.layers[li].self_attn.q_proj.weight
            o = orig_w[f"L{li}_q"]
            s0, s1 = hi * GLOBAL_HEAD_DIM, (hi + 1) * GLOBAL_HEAD_DIM
            w[s0:s1].copy_((o[s0:s1].float() + d_t.float()).to(dtype=w.dtype, device=w.device))
            n_params += int(d_t.numel())
            l2_sq += float(d_t.float().pow(2).sum().item())
        if payload.get("has_donor_k", False):
            d_k = payload["dk_donor"]
            w = lm.layers[DONOR_K_LAYER].self_attn.k_proj.weight
            o = orig_w["L14_k"]
            w.copy_((o.float() + d_k.float()).to(dtype=w.dtype, device=w.device))
            n_params += int(d_k.numel())
            l2_sq += float(d_k.float().pow(2).sum().item())
    return {"n_params": n_params, "delta_l2": round(math.sqrt(l2_sq), 5)}


def chunked_top32_kl_gemma(
    h_stu_post: Any,
    h_ref_post: Any,
    W_lm: Any,
    softcap: float | None,
    target_ids: Any,
    valid_mask: Any,
    top_k: int = KL_TOP_K,
    t_chunk: int = 64,
    m_chunk: int = 64,
) -> tuple[Any, int]:
    """
    Exact memory-light do-no-harm top-32 KL for Gemma 4 (V=262,144, softcap=30.0).
    Active ONLY at valid positions where frozen ref already ranks true next token first.
    Never materializes [B, T-1, 262144] with autograd!
    """
    import torch
    import torch.nn.functional as F

    bsz, seqlen, d_dim = h_stu_post.shape
    sel_b_list = []
    sel_t_list = []
    tv_r_list = []
    ti_list = []

    with torch.no_grad():
        for bi in range(bsz):
            vm_b = valid_mask[bi, 1:].bool()
            if not vm_b.any():
                continue
            tgt_b = target_ids[bi, 1:]
            hr_b = h_ref_post[bi, :-1, :]  # [T-1, D] bf16
            t_tot = seqlen - 1
            for t0 in range(0, t_tot, t_chunk):
                t1 = min(t_tot, t0 + t_chunk)
                vm_c = vm_b[t0:t1]
                if not vm_c.any():
                    continue
                # bf16 lm_head -> fp32 softcap matches Gemma4ForConditionalGeneration.forward
                lg_c = F.linear(hr_b[t0:t1].to(W_lm.dtype), W_lm)
                cm_c = vm_c & (lg_c.argmax(dim=-1) == tgt_b[t0:t1])
                if not cm_c.any():
                    continue
                rel_idx = torch.nonzero(cm_c, as_tuple=False).squeeze(-1)
                raw_top, ti_c = torch.topk(lg_c[rel_idx].float(), k=top_k, dim=-1)
                tv_r_c = apply_softcap(raw_top, softcap)
                sel_b_list.append(torch.full_like(rel_idx, bi))
                sel_t_list.append(rel_idx + t0)
                tv_r_list.append(tv_r_c)
                ti_list.append(ti_c)

    if not tv_r_list:
        return h_stu_post.sum() * 0.0, 0

    sel_b = torch.cat(sel_b_list, dim=0)
    sel_t = torch.cat(sel_t_list, dim=0)
    top_vals_r = torch.cat(tv_r_list, dim=0)   # [M, K] fp32
    top_idx = torch.cat(ti_list, dim=0)        # [M, K] int64
    n_corr = int(top_vals_r.shape[0])

    hs_sel = h_stu_post[sel_b, sel_t, :]       # [M, D] bf16 (with grad!)
    tv_s_chunks = []
    for m0 in range(0, n_corr, m_chunk):
        m1 = min(n_corr, m0 + m_chunk)
        mc = m1 - m0
        idx_c = top_idx[m0:m1]
        w_c = W_lm.index_select(0, idx_c.reshape(-1)).view(mc, top_k, d_dim)
        raw_s = torch.bmm(w_c, hs_sel[m0:m1].to(w_c.dtype).unsqueeze(-1)).squeeze(-1).float()
        tv_s_chunks.append(apply_softcap(raw_s, softcap))
    top_vals_s = torch.cat(tv_s_chunks, dim=0)

    p_r = F.softmax(top_vals_r, dim=-1)
    log_p_r = F.log_softmax(top_vals_r, dim=-1)
    log_p_s = F.log_softmax(top_vals_s, dim=-1)
    kl = torch.sum(p_r * (log_p_r - log_p_s), dim=-1).mean()
    return kl, n_corr


def eval_fp32_readout_batched(
    lm: Any,
    W_lm: Any,
    softcap: float | None,
    id_lists: list[list[int]],
    pad_id: int,
    class_tids: list[int],
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact chunked fp32 full-vocab argmax + softcapped fp32 class logits at final token t_read.
    Does NOT double-RMSNorm lm(...).last_hidden_state (already post-norm!).
    """
    import torch
    import torch.nn.functional as F

    N = len(id_lists)
    V = int(W_lm.shape[0])
    C = len(class_tids)
    top1 = np.empty(N, dtype=np.int64)
    cls_lg = np.empty((N, C), dtype=np.float32)

    cls_t = torch.tensor(class_tids, dtype=torch.long, device=W_lm.device)
    W_cls_f = W_lm.index_select(0, cls_t).detach().float()

    order = sorted(range(N), key=lambda i: len(id_lists[i]))
    with torch.inference_mode():
        for b0 in range(0, N, batch_size):
            bidxs = order[b0 : b0 + batch_size]
            lens = [len(id_lists[i]) for i in bidxs]
            maxL = max(lens)
            B = len(bidxs)
            inp = torch.full((B, maxL), pad_id, dtype=torch.long, device=W_lm.device)
            am = torch.zeros((B, maxL), dtype=torch.long, device=W_lm.device)
            for bi, i in enumerate(bidxs):
                L = lens[bi]
                inp[bi, :L] = torch.tensor(id_lists[i], dtype=torch.long, device=W_lm.device)
                am[bi, :L] = 1
            last_pos = torch.tensor([L - 1 for L in lens], dtype=torch.long, device=W_lm.device)
            hs = lm(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state
            hf = hs[torch.arange(B, device=W_lm.device), last_pos, :].float()  # exact post-norm fp32

            # Chunked exact fp32 full-vocab argmax (monotonic softcap preserves argmax)
            best_val = torch.full((B,), -float("inf"), dtype=torch.float32, device=W_lm.device)
            best_id = torch.zeros((B,), dtype=torch.long, device=W_lm.device)
            for v0 in range(0, V, VOCAB_CHUNK):
                v1 = min(V, v0 + VOCAB_CHUNK)
                z = F.linear(hf, W_lm[v0:v1].float())
                mv, mi = z.max(dim=-1)
                upd = mv > best_val
                best_val = torch.where(upd, mv, best_val)
                best_id = torch.where(upd, mi + v0, best_id)

            c_z = apply_softcap(F.linear(hf, W_cls_f), softcap)
            b_np = best_id.cpu().numpy()
            c_np = c_z.cpu().numpy()
            for bi, i in enumerate(bidxs):
                top1[i] = int(b_np[bi])
                cls_lg[i] = c_np[bi]
    return top1, cls_lg


def eval_wt2_nll_gemma(
    lm: Any,
    W_lm: Any,
    softcap: float | None,
    wt2_chunks: list[list[int]],
    t_chunk: int = 64,
) -> float:
    """Exact fp32 softcapped next-token NLL over fixed WT2 test chunks (vocab-chunked logsumexp)."""
    import torch
    import torch.nn.functional as F

    V = int(W_lm.shape[0])
    dev = W_lm.device
    tot_nll = 0.0
    tot_tok = 0
    with torch.inference_mode():
        for ch in wt2_chunks:
            inp = torch.tensor([ch], dtype=torch.long, device=dev)
            h = lm(input_ids=inp, use_cache=False).last_hidden_state[0, :-1, :].float()
            tgt = inp[0, 1:]
            T = int(h.shape[0])
            for t0 in range(0, T, t_chunk):
                t1 = min(T, t0 + t_chunk)
                hc = h[t0:t1]
                tc_ids = tgt[t0:t1]
                # Streaming logsumexp over vocab chunks after softcap
                lse = None
                tgt_lg = torch.empty((t1 - t0,), dtype=torch.float32, device=dev)
                for v0 in range(0, V, VOCAB_CHUNK):
                    v1 = min(V, v0 + VOCAB_CHUNK)
                    zc = apply_softcap(F.linear(hc, W_lm[v0:v1].float()), softcap)
                    clse = torch.logsumexp(zc, dim=-1)
                    lse = clse if lse is None else torch.logaddexp(lse, clse)
                    in_c = (tc_ids >= v0) & (tc_ids < v1)
                    if in_c.any():
                        ri = torch.nonzero(in_c, as_tuple=False).squeeze(-1)
                        tgt_lg[ri] = zc[ri, tc_ids[ri] - v0]
                nll_c = (lse - tgt_lg).sum().item()
                tot_nll += float(nll_c)
                tot_tok += int(t1 - t0)
    return tot_nll / float(max(1, tot_tok))


def eval_r2_order_gemma(
    lm: Any,
    W_lm: Any,
    softcap: float | None,
    r2_probs: list[dict[str, Any]],
    bos_id: int,
    pad_id: int,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Single-token forced-choice logit evaluation on open-book R2 across ob_mod.R2_CONDS."""
    import torch
    import torch.nn.functional as F

    all_ids: list[list[int]] = []
    all_pairs: list[tuple[int, int]] = []
    cond_slices: dict[str, tuple[int, int]] = {}
    for cn in ob_mod.R2_CONDS:
        i0 = len(all_ids)
        for pr in r2_probs:
            fc = pr["forced_choice"][cn]
            pids = list(fc["prefix_ids"])
            if not pids or pids[0] != bos_id:
                pids = [bos_id] + pids
            all_ids.append(pids)
            all_pairs.append((int(fc["tid_fix"]), int(fc["tid_bug"])))
        cond_slices[cn] = (i0, len(all_ids))

    N = len(all_ids)
    dev = W_lm.device
    margins = np.empty(N, dtype=np.float64)
    p_fix = np.empty(N, dtype=np.float64)
    order = sorted(range(N), key=lambda i: len(all_ids[i]))
    with torch.inference_mode():
        for b0 in range(0, N, batch_size):
            bidxs = order[b0 : b0 + batch_size]
            lens = [len(all_ids[i]) for i in bidxs]
            maxL = max(lens)
            B = len(bidxs)
            inp = torch.full((B, maxL), pad_id, dtype=torch.long, device=dev)
            am = torch.zeros((B, maxL), dtype=torch.long, device=dev)
            for bi, i in enumerate(bidxs):
                L = lens[bi]
                inp[bi, :L] = torch.tensor(all_ids[i], dtype=torch.long, device=dev)
                am[bi, :L] = 1
            lp = torch.tensor([L - 1 for L in lens], dtype=torch.long, device=dev)
            hs = lm(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state
            hf = hs[torch.arange(B, device=dev), lp, :].float()
            tf = torch.tensor([all_pairs[i][0] for i in bidxs], dtype=torch.long, device=dev)
            tb = torch.tensor([all_pairs[i][1] for i in bidxs], dtype=torch.long, device=dev)
            wf = W_lm.index_select(0, tf).float()
            wb = W_lm.index_select(0, tb).float()
            lf = apply_softcap((hf * wf).sum(dim=-1), softcap)
            lb = apply_softcap((hf * wb).sum(dim=-1), softcap)
            mg = (lf - lb).cpu().numpy()
            pf = torch.sigmoid(lf - lb).cpu().numpy()
            for bi, i in enumerate(bidxs):
                margins[i] = float(mg[bi])
                p_fix[i] = float(pf[bi])

    out: dict[str, Any] = {"n_problems": len(r2_probs), "by_cond": {}, "_p_fix_by_cond": {}, "_hit_by_cond": {}}
    for cn, (i0, i1) in cond_slices.items():
        pf_c = p_fix[i0:i1]
        mg_c = margins[i0:i1]
        ht_c = (mg_c > 0.0).astype(np.float64)
        out["by_cond"][cn] = {
            "mean_p_fix": round(float(pf_c.mean()), 5),
            "hit_fix": round(float(ht_c.mean()), 5),
            "mean_margin": round(float(mg_c.mean()), 5),
        }
        out["_p_fix_by_cond"][cn] = pf_c
        out["_hit_by_cond"][cn] = ht_c

    # Order shift = preference for SECOND position over FIRST position (labelled & unlabelled)
    for tag, c_sec, c_fst in [
        ("labelled", "labelled_buggy_first", "labelled_fixed_first"),
        ("unlabelled", "unlabelled_buggy_first", "unlabelled_fixed_first"),
    ]:
        if c_sec in out["_p_fix_by_cond"] and c_fst in out["_p_fix_by_cond"]:
            d_pf = out["_p_fix_by_cond"][c_sec] - out["_p_fix_by_cond"][c_fst]
            d_ht = out["_hit_by_cond"][c_sec] - out["_hit_by_cond"][c_fst]
            out[f"order_{tag}_pfix_mean"] = round(float(d_pf.mean()), 5)
            out[f"order_{tag}_hit_mean"] = round(float(d_ht.mean()), 5)
    return out


def capture_selected_heads_attn(
    model: Any,
    id_lists: list[list[int]],
    target_pos_dict: dict[str, list[int]],
    heads_to_save: list[tuple[int, int]],
    pad_id: int,
    batch_size: int = 32,
) -> dict[str, dict[str, float]]:
    """Capture exact t_read attention on selected heads using native eager mode."""
    import torch

    lm = model.model.language_model
    layers = lm.layers
    need_layers = sorted(set(li for li, _ in heads_to_save))
    N = len(id_lists)
    t_names = list(target_pos_dict.keys())
    buf = {(li, hi): {tn: np.empty(N, dtype=np.float32) for tn in t_names} for li, hi in heads_to_save}

    prev = set_gemma_attn_impl(model, "eager")
    cur_bidxs: list[int] = []
    cur_last: Any = None
    checked: set[int] = set()

    def _mk_hook(li: int):
        hs_in = [hi for l2, hi in heads_to_save if l2 == li]
        def _post(_m: Any, _a: Any, ret: Any) -> None:
            aw = ret[1]
            assert aw is not None, f"Gemma4 L{li} attn_weights=None in eager!"
            B = aw.shape[0]
            probs = aw[torch.arange(B, device=aw.device), :, cur_last, :].float()
            if li not in checked:
                rs = probs.sum(dim=-1)
                assert float((rs - 1.0).abs().max().item()) < 5e-2, f"L{li} attn sum drift"
                checked.add(li)
            for tn in t_names:
                tp = torch.tensor([target_pos_dict[tn][i] for i in cur_bidxs], dtype=torch.long, device=aw.device)
                for hi in hs_in:
                    g = probs[torch.arange(B, device=aw.device), hi, tp].cpu().numpy()
                    buf[(li, hi)][tn][cur_bidxs] = g
        return _post

    hooks = [layers[li].self_attn.register_forward_hook(_mk_hook(li)) for li in need_layers]
    order = sorted(range(N), key=lambda i: len(id_lists[i]))
    try:
        with torch.inference_mode():
            for b0 in range(0, N, batch_size):
                cur_bidxs = order[b0 : b0 + batch_size]
                lens = [len(id_lists[i]) for i in cur_bidxs]
                maxL = max(lens)
                B = len(cur_bidxs)
                inp = torch.full((B, maxL), pad_id, dtype=torch.long, device="cuda")
                am = torch.zeros((B, maxL), dtype=torch.long, device="cuda")
                for bi, i in enumerate(cur_bidxs):
                    L = lens[bi]
                    inp[bi, :L] = torch.tensor(id_lists[i], dtype=torch.long, device="cuda")
                    am[bi, :L] = 1
                cur_last = torch.tensor([L - 1 for L in lens], dtype=torch.long, device="cuda")
                _ = lm(input_ids=inp, attention_mask=am, use_cache=False)
    finally:
        for hk in hooks:
            hk.remove()
        set_gemma_attn_impl(model, prev[2] or "sdpa")

    res: dict[str, dict[str, float]] = {}
    for li, hi in heads_to_save:
        nm = f"L{li}H{hi}"
        d_out = {tn: round(float(buf[(li, hi)][tn].mean()), 5) for tn in t_names}
        d_out["other"] = round(float(1.0 - sum(float(buf[(li, hi)][tn].mean()) for tn in t_names)), 5)
        res[nm] = d_out
    return res


def score_lookup_breakdown(
    items: list[dict[str, Any]],
    top1_ids: np.ndarray,
    digit_tid_by_val: dict[int, int],
    digit_set: set[int],
    is_3a: bool,
) -> dict[str, Any]:
    """Unmerged per-cell newest / first / (mid) / other / non_digit + pooled all_1280."""
    def _agg(idxs: list[int]) -> dict[str, Any]:
        n = len(idxs)
        sn = sf = sm = so = nd = 0
        for i in idxs:
            it = items[i]
            t = int(top1_ids[i])
            t_new = digit_tid_by_val[int(it["ans_val"])]
            t_fst = digit_tid_by_val[int(it["val_first"] if is_3a else it["stale_vals"][0])]
            t_mid = digit_tid_by_val[int(it["val_mid"])] if is_3a else -1
            if t == t_new:
                sn += 1
            elif t == t_fst:
                sf += 1
            elif is_3a and t == t_mid:
                sm += 1
                so += 1
            else:
                so += 1
                if t not in digit_set:
                    nd += 1
        rec: dict[str, Any] = {
            "n": n,
            "said_newest": round(sn / n, 5),
            "said_first": round(sf / n, 5),
            "said_other": round(so / n, 5),
            "non_digit": round(nd / n, 5),
        }
        if is_3a:
            rec["said_mid"] = round(sm / n, 5)
            rec["said_other_excl_mid"] = round((so - sm) / n, 5)
        return rec

    by_cell: dict[str, list[int]] = {}
    for i, it in enumerate(items):
        tag = f"{it['layout']}_{'recent' if it['is_recent'] else 'not_recent'}"
        by_cell.setdefault(tag, []).append(i)
    return {
        "all_1280": _agg(list(range(len(items)))),
        "by_cell": {k: _agg(by_cell[k]) for k in sorted(by_cell)},
    }


def make_padded_batch(seqs: list[list[int]], pad_id: int, device: Any):
    import torch
    B = len(seqs)
    maxL = max(len(s) for s in seqs)
    inp = torch.full((B, maxL), pad_id, dtype=torch.long, device=device)
    att = torch.zeros((B, maxL), dtype=torch.long, device=device)
    for bi, s in enumerate(seqs):
        L = len(s)
        inp[bi, :L] = torch.tensor(s, dtype=torch.long, device=device)
        att[bi, :L] = 1
    return inp, att


def eval_dev_kl_gemma(
    lm: Any,
    W_lm: Any,
    softcap: float | None,
    dv_seqs: list[list[int]],
    ref_cache: list[tuple[Any, Any, Any]],
    pad_id: int,
    batch_size: int = 4,
) -> float:
    """Exact mean dev KL over fixed retokenized dev_local passages vs cached step-0 ref."""
    import torch
    import torch.nn.functional as F

    dev = W_lm.device
    tot_kl = 0.0
    tot_n = 0
    with torch.inference_mode():
        for bi_c, b0 in enumerate(range(0, len(dv_seqs), batch_size)):
            seqs = dv_seqs[b0 : b0 + batch_size]
            sel_b, sel_t, top_r, top_i = ref_cache[bi_c]
            if top_r.shape[0] == 0:
                continue
            inp, att = make_padded_batch(seqs, pad_id, dev)
            hs = lm(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state
            hs_sel = hs[sel_b.to(dev), sel_t.to(dev), :]
            ti_d = top_i.to(dev)
            tr_d = top_r.to(dev)
            mc = int(tr_d.shape[0])
            tv_s_l = []
            for m0 in range(0, mc, 64):
                m1 = min(mc, m0 + 64)
                wc = W_lm.index_select(0, ti_d[m0:m1].reshape(-1)).view(m1 - m0, KL_TOP_K, D_MODEL)
                rs = torch.bmm(wc, hs_sel[m0:m1].to(wc.dtype).unsqueeze(-1)).squeeze(-1).float()
                tv_s_l.append(apply_softcap(rs, softcap))
            tv_s = torch.cat(tv_s_l, dim=0)
            pr = F.softmax(tr_d, dim=-1)
            kl_sum = torch.sum(pr * (F.log_softmax(tr_d, dim=-1) - F.log_softmax(tv_s, dim=-1)), dim=-1).sum().item()
            tot_kl += float(kl_sum)
            tot_n += mc
    return tot_kl / float(max(1, tot_n))


def build_dev_ref_cache(
    lm: Any,
    W_lm: Any,
    softcap: float | None,
    dv_seqs: list[list[int]],
    pad_id: int,
    batch_size: int = 4,
) -> list[tuple[Any, Any, Any, Any]]:
    import torch
    import torch.nn.functional as F

    dev = W_lm.device
    cache = []
    with torch.inference_mode():
        for b0 in range(0, len(dv_seqs), batch_size):
            seqs = dv_seqs[b0 : b0 + batch_size]
            inp, att = make_padded_batch(seqs, pad_id, dev)
            hr = lm(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state
            sb_l, st_l, tr_l, ti_l = [], [], [], []
            B, T, _ = hr.shape
            for bi in range(B):
                vm_b = att[bi, 1:].bool()
                tgt_b = inp[bi, 1:]
                for t0 in range(0, T - 1, 64):
                    t1 = min(T - 1, t0 + 64)
                    vm_c = vm_b[t0:t1]
                    if not vm_c.any():
                        continue
                    lg_c = F.linear(hr[bi, t0:t1].to(W_lm.dtype), W_lm)
                    cm_c = vm_c & (lg_c.argmax(dim=-1) == tgt_b[t0:t1])
                    if not cm_c.any():
                        continue
                    ri = torch.nonzero(cm_c, as_tuple=False).squeeze(-1)
                    rt, ti = torch.topk(lg_c[ri].float(), k=KL_TOP_K, dim=-1)
                    sb_l.append(torch.full_like(ri, bi).cpu())
                    st_l.append((ri + t0).cpu())
                    tr_l.append(apply_softcap(rt, softcap).cpu())
                    ti_l.append(ti.cpu())
            if tr_l:
                cache.append((torch.cat(sb_l), torch.cat(st_l), torch.cat(tr_l), torch.cat(ti_l)))
            else:
                z = torch.empty((0,), dtype=torch.long)
                cache.append((z, z, torch.empty((0, KL_TOP_K)), torch.empty((0, KL_TOP_K), dtype=torch.long)))
    return cache


def mode_self_test(args: argparse.Namespace) -> None:
    t0 = time.time()
    from transformers import AutoTokenizer

    # 1. Verdict boundary checks (incl. explicit WORSE)
    assert decide_gemma_pilot_verdict(0.081, 0.010, 0.081, 0.000)["label"] == "WORSE"
    assert decide_gemma_pilot_verdict(0.081, 0.900, 0.081, 0.060)["label"] == "WORSE"
    assert decide_gemma_pilot_verdict(0.081, 0.500, 0.100, 0.002)["label"] == "REPAIR_REPLICATES_IN_GEMMA"
    assert decide_gemma_pilot_verdict(0.081, 0.110, 0.081, 0.001)["label"] == "NO_REPLICATION"
    assert decide_gemma_pilot_verdict(0.081, 0.220, 0.081, 0.001)["label"] == "PARTIAL"
    assert decide_gemma_pilot_verdict(0.081, 0.500, 0.400, 0.001)["label"] == "PARTIAL"

    # 2. Disjointness of target & control heads
    assert set(TARGET_HEADS).isdisjoint(set(CTRL_HEADS))
    assert set(CTRL_HEADS).isdisjoint(set(INSPECT_EXTRA_HEADS))
    assert sorted(li for li, _ in TARGET_HEADS) == sorted(li for li, _ in CTRL_HEADS)

    # 3. Check Gemma-4 tokenizer, native BOS, single-digit IDs, span locator on s2a & s3a, R2 prep
    hf_hub = Path(args.hf_hub)
    g_snap = hf_hub / "models--google--gemma-4-E2B" / "snapshots" / GEMMA_E2B_REV
    gtok = AutoTokenizer.from_pretrained(str(g_snap), local_files_only=True)
    for d in range(10):
        enc = gtok.encode(str(d), add_special_tokens=False)
        assert len(enc) == 1, f"Digit {d} not single token: {enc}"

    s2_sm = gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=10)
    s3_sm = gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=10)
    for it in s2_sm[:16]:
        _ = encode_with_bos(gtok, it["prompt"])
        sn = it["spans"][it["k_ans"]]
        sf = it["spans"][it["stale_stmt_idxs"][0]]
        _ = fb_mod.locate_single_char_tok(gtok, it["prompt"], sn["val_s"], sn["val_e"], str(it["ans_val"]))
        _ = fb_mod.locate_single_char_tok(gtok, it["prompt"], sf["val_s"], sf["val_e"], str(it["stale_vals"][0]))
    for it in s3_sm[:16]:
        _ = encode_with_bos(gtok, it["prompt"])
        sn = it["spans"][it["k_ans"]]
        sf = it["spans"][it["k_first"]]
        sm = it["spans"][it["k_mid"]]
        _ = fb_mod.locate_single_char_tok(gtok, it["prompt"], sn["val_s"], sn["val_e"], str(it["ans_val"]))
        _ = fb_mod.locate_single_char_tok(gtok, it["prompt"], sf["val_s"], sf["val_e"], str(it["val_first"]))
        _ = fb_mod.locate_single_char_tok(gtok, it["prompt"], sm["val_s"], sm["val_e"], str(it["val_mid"]))

    # 4. Synthetic CPU check of chunked_top32_kl vs dense KL
    import torch
    import torch.nn.functional as F
    torch.manual_seed(0)
    B, T, D, V = 2, 10, 16, 128
    W = torch.randn(V, D, dtype=torch.bfloat16)
    hr = torch.randn(B, T, D, dtype=torch.bfloat16)
    hs = (hr.float() + 0.1 * torch.randn(B, T, D)).to(torch.bfloat16).requires_grad_(True)
    lr_full = apply_softcap(F.linear(hr, W).float(), 30.0)
    tgt = torch.zeros(B, T, dtype=torch.long)
    tgt[:, 1:] = lr_full[:, :-1].argmax(dim=-1)
    att = torch.ones(B, T, dtype=torch.long)
    kl_ch, nc_ch = chunked_top32_kl_gemma(hs, hr, W, 30.0, tgt, att, top_k=16, t_chunk=4, m_chunk=5)
    ls_full = apply_softcap(F.linear(hs, W).float(), 30.0)
    tv_r, ti = torch.topk(lr_full[:, :-1].reshape(-1, V), k=16, dim=-1)
    tv_s = torch.gather(ls_full[:, :-1].reshape(-1, V), dim=-1, index=ti)
    kl_dn = torch.sum(F.softmax(tv_r, -1) * (F.log_softmax(tv_r, -1) - F.log_softmax(tv_s, -1)), -1).mean()
    diff_kl = float((kl_ch - kl_dn).abs().item())
    assert nc_ch == B * (T - 1) and diff_kl < 1e-2, f"KL parity fail: nc={nc_ch} diff={diff_kl}"

    # 5. Check R2 problems build cleanly with Gemma-4 tokenizer
    dd = Path(args.data_dir)
    he_rows = json.loads((dd / "humaneval_164.json").read_text())
    mb_rows = json.loads((dd / "sanitized-mbpp.json").read_text())
    r2_probs, r2_meta = ob_mod.prepare_r2_r3_problems(he_rows, mb_rows, gtok)
    assert len(r2_probs) > 50, f"Unexpectedly few R2 probs: {len(r2_probs)}"

    out = {
        "status": "SELF_TEST_PASS",
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "kl_cpu_diff": round(diff_kl, 6),
        "n_r2_probs_gemma": len(r2_probs),
        "r2_conds": list(ob_mod.R2_CONDS),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    print(json.dumps(out))


def mode_run(args: argparse.Namespace) -> None:
    t_start = time.time()
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    script_sha = sha256_file(Path(__file__).resolve())
    hf_hub = Path(args.hf_hub)
    dd = Path(args.data_dir)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out)

    g_snap = hf_hub / "models--google--gemma-4-E2B" / "snapshots" / GEMMA_E2B_REV
    q_snap = hf_hub / "models--Qwen--Qwen3-0.6B-Base" / "snapshots" / QWEN_06B_REV
    gtok = AutoTokenizer.from_pretrained(str(g_snap), local_files_only=True)
    qtok = AutoTokenizer.from_pretrained(str(q_snap), local_files_only=True)
    bos_id = int(gtok.bos_token_id)
    pad_id = int(gtok.pad_token_id)
    digit_tid_by_val = {d: int(gtok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)}
    digit_set = set(digit_tid_by_val.values())

    # --- Build datasets (CPU) ---
    print("[PREP] Generating datasets & retokenizing KL passages...", flush=True)
    tr_items = rt_mod.base_mod.generate_lookup_dataset(seed=rt_mod.SEED_REPAIR_TRAIN, n_per_cell=1000)
    assert len(tr_items) == 8000
    tr_ids = [encode_with_bos(gtok, x["prompt"]) for x in tr_items]
    tr_ans = [digit_tid_by_val[int(x["ans_val"])] for x in tr_items]
    tr_prompts_sha = hashlib.sha256("\n".join(x["prompt"] for x in tr_items).encode("utf-8")).hexdigest()

    s2a = gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=160)
    s3a = gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=160)
    lk2_fresh = rt_mod.base_mod.generate_lookup_dataset(seed=bnd_mod.SEED_LOOKUP_2A_FRESH, n_per_cell=160)
    lk3_fresh = gc_mod.pa_mod.generate_three_assign_dataset(seed=bnd_mod.SEED_LOOKUP_3A_FRESH, n_per_cell=160)

    # Verify zero train/eval prompt overlap
    tr_set = {x["prompt"] for x in tr_items}
    eval_lk_set = {x["prompt"] for x in (s2a + s3a + lk2_fresh + lk3_fresh)}
    assert tr_set.isdisjoint(eval_lk_set), "Train/eval prompt overlap detected!"

    # Census c2 (Form A3 primary hint-free + compute_inc A2)
    cd = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_DISC, n_per_form=160)
    cc = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_CONF, n_per_form=160)
    prior_c = {x["prompt"] for fd in (cd, cc) for fdict in fd.values() for lst in fdict.values() for x in lst}
    c2 = gc_mod.generate_census_dataset(seed=bnd_mod.SEED_CENSUS_CONF2, n_per_form=160, exclude_prompts=prior_c)
    c2_fams = sorted(c2.keys())

    # Scope V1/V2 (Python commented A, Python comment-stripped A_nocomment_diag, Prose B)
    scope_all = fb_mod.generate_scope_v1_v2(seed=fb_mod.SEED_SCOPE, n_per_cell=160, exclude_prompts=prior_c)

    # Attention target subsets (s2a & s3a prose_ledger_nr and python_assign_nr)
    attn_sets: dict[str, tuple[list[list[int]], dict[str, list[int]]]] = {}
    for sc_name, sc_list, is_3a in [("s2a", s2a, False), ("s3a", s3a, True)]:
        for lay in ("prose_ledger", "python_assign"):
            sub = [x for x in sc_list if x["layout"] == lay and not x["is_recent"]]
            ids_s = [encode_with_bos(gtok, x["prompt"]) for x in sub]
            p_new, p_fst, p_mid = [], [], []
            for x in sub:
                sn = x["spans"][x["k_ans"]]
                sf = x["spans"][x["k_first"] if is_3a else x["stale_stmt_idxs"][0]]
                p_new.append(fb_mod.locate_single_char_tok(gtok, x["prompt"], sn["val_s"], sn["val_e"], str(x["ans_val"])))
                p_fst.append(fb_mod.locate_single_char_tok(gtok, x["prompt"], sf["val_s"], sf["val_e"], str(x["val_first"] if is_3a else x["stale_vals"][0])))
                if is_3a:
                    sm = x["spans"][x["k_mid"]]
                    p_mid.append(fb_mod.locate_single_char_tok(gtok, x["prompt"], sm["val_s"], sm["val_e"], str(x["val_mid"])))
            tpd = {"newest": p_new, "first": p_fst}
            if is_3a:
                tpd["mid"] = p_mid
            attn_sets[f"{sc_name}:{lay}_not_recent"] = (ids_s, tpd)

    # Retokenize KL passages
    kl_tr_seqs, kl_dv_seqs, kl_meta = retokenize_kl_passages(
        dd / "live_sync_frames_pack.npz", qtok, gtok, KL_POOL_TRAIN_N, KL_DEV_N, KL_MAX_LEN, SEED_KL_SAMPLE
    )
    del qtok

    # WT2 fixed chunks (32 x 512 = 16,384 tokens)
    wt2_lines = json.loads((dd / "wikitext2_raw_test.json").read_text())
    wt2_text = "\n\n".join(x for x in wt2_lines if str(x).strip())
    wt2_all_ids = gtok.encode(wt2_text, add_special_tokens=False)
    wt2_chunks = [
        wt2_all_ids[i : i + WT2_SEQ_LEN]
        for i in range(0, min(len(wt2_all_ids) - WT2_SEQ_LEN, WT2_MAX_CHUNKS * WT2_SEQ_LEN), WT2_SEQ_LEN)
    ]
    assert len(wt2_chunks) == WT2_MAX_CHUNKS

    # Open-book R2 forced-choice problems
    he_rows = json.loads((dd / "humaneval_164.json").read_text())
    mb_rows = json.loads((dd / "sanitized-mbpp.json").read_text())
    r2_probs, _ = ob_mod.prepare_r2_r3_problems(he_rows, mb_rows, gtok)

    # Assemble flat single-token eval bank
    st_ids: list[list[int]] = []
    st_slices: dict[str, tuple[int, int]] = {}

    def _reg_st(name: str, prompts: list[str]) -> None:
        i0 = len(st_ids)
        for p in prompts:
            st_ids.append(encode_with_bos(gtok, p))
        st_slices[name] = (i0, len(st_ids))

    _reg_st("s2a", [x["prompt"] for x in s2a])
    _reg_st("s3a", [x["prompt"] for x in s3a])
    _reg_st("lk2_fresh", [x["prompt"] for x in lk2_fresh])
    _reg_st("lk3_fresh", [x["prompt"] for x in lk3_fresh])

    c2_meta: dict[str, list[dict[str, Any]]] = {}
    all_cls_set = set(digit_set)
    for fam in c2_fams:
        for fm in ("A", "B"):
            lst_f = c2[fam][fm]
            _reg_st(f"c2:{fam}:{fm}", [x["prompt"] for x in lst_f])
            c2_meta[f"c2:{fam}:{fm}"] = lst_f
            for x in lst_f:
                for cs in x["classes_str"]:
                    enc = gtok.encode(str(cs), add_special_tokens=False)
                    assert len(enc) == 1, f"Non-single-token class {fam}:{fm}:{cs!r}->{enc}"
                    all_cls_set.add(int(enc[0]))
        if fam in sr1_mod.FAMS_3:
            lst_a = c2[fam]["A"]
            _reg_st(f"c2:{fam}:A2", [cw_mod.to_form_a2(x["prompt"]) for x in lst_a])
            c2_meta[f"c2:{fam}:A2"] = lst_a
            _reg_st(f"c2:{fam}:A3", [cw_mod.to_form_a3(x["prompt"]) for x in lst_a])
            c2_meta[f"c2:{fam}:A3"] = lst_a

    scope_meta: dict[str, list[dict[str, Any]]] = {}
    for var in ("V1", "V2"):
        _reg_st(f"scope_{var}:py_cmt", [x["prompt"] for x in scope_all[var]["A"]])
        scope_meta[f"scope_{var}:py_cmt"] = scope_all[var]["A"]
        _reg_st(f"scope_{var}:py_nocmt", [sr1_mod.strip_scope_comment_py(x["prompt"]) for x in scope_all[var]["A"]])
        scope_meta[f"scope_{var}:py_nocmt"] = scope_all[var]["A"]
        _reg_st(f"scope_{var}:prose", [x["prompt"] for x in scope_all[var]["B"]])
        scope_meta[f"scope_{var}:prose"] = scope_all[var]["B"]

    all_cls = sorted(all_cls_set)
    tid_to_ci = {t: i for i, t in enumerate(all_cls)}
    print(
        f"[PREP OK] total_st={len(st_ids)} kl_tr={len(kl_tr_seqs)} kl_dv={len(kl_dv_seqs)} "
        f"wt2_chunks={len(wt2_chunks)} r2={len(r2_probs)} ({time.time() - t_start:.1f}s)",
        flush=True,
    )

    # --- Load Gemma-4-E2B ---
    model, lm, layers, norm, lm_head, softcap = gc_mod.load_base_model(g_snap, "gemma4")
    del norm  # unused directly; lm.forward applies self.norm before returning last_hidden_state!
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    set_gemma_attn_impl(model, "sdpa")
    W_lm = lm_head.weight.detach()
    dev = W_lm.device

    # Architectural invariants assert
    assert len(layers) == 35
    assert float(softcap) == 30.0
    a14 = layers[DONOR_K_LAYER].self_attn
    a24 = layers[24].self_attn
    a29 = layers[29].self_attn
    assert not bool(a14.is_kv_shared_layer) and bool(a14.store_full_length_kv)
    assert a14.v_proj is not None, "Expected attention_k_eq_v=False on Gemma-4-E2B!"
    assert int(a14.head_dim) == GLOBAL_HEAD_DIM and int(a14.k_proj.out_features) == GLOBAL_HEAD_DIM
    assert a14.k_proj.bias is None
    for li, aa in [(24, a24), (29, a29)]:
        assert bool(aa.is_kv_shared_layer), f"Expected L{li} is_kv_shared_layer=True!"
        assert int(aa.head_dim) == GLOBAL_HEAD_DIM and int(aa.q_proj.out_features) == 8 * GLOBAL_HEAD_DIM
        assert aa.q_proj.bias is None

    # Startup exact logit parity check (bf16 & fp32, catching any double-RMSNorm or softcap bug!)
    with torch.inference_mode():
        p_inp, p_att = make_padded_batch(st_ids[:4], pad_id, dev)
        ref_lg = model(input_ids=p_inp, attention_mask=p_att, logits_to_keep=1, use_cache=False).logits[:, -1, :]
        h_last = lm(input_ids=p_inp, attention_mask=p_att, use_cache=False).last_hidden_state[:, -1, :]
        our_bf16 = apply_softcap(F.linear(h_last, W_lm), softcap)
        our_fp32 = apply_softcap(F.linear(h_last.float(), W_lm.float()), softcap)
        par_bf16 = float((our_bf16.float() - ref_lg.float()).abs().max().item())
        par_fp32 = float((our_fp32 - ref_lg.float()).abs().max().item())
        assert par_bf16 < 1e-3, f"Startup bf16 parity FAIL: {par_bf16}"
        assert par_fp32 < 0.5, f"Startup fp32 parity FAIL: {par_fp32}"

        # Startup chunked_top32_kl exact parity vs dense on 2 KL rows
        k_inp, k_att = make_padded_batch([s[:64] for s in kl_dv_seqs[:2]], pad_id, dev)
        h_k = lm(input_ids=k_inp, attention_mask=k_att, use_cache=False).last_hidden_state
        h_k_p = (h_k.float() + 0.05).to(h_k.dtype)
        kl_c, nc_c = chunked_top32_kl_gemma(h_k_p, h_k, W_lm, softcap, k_inp, k_att, top_k=KL_TOP_K)
        lr_d = apply_softcap(F.linear(h_k, W_lm).float(), softcap)
        ls_d = apply_softcap(F.linear(h_k_p, W_lm).float(), softcap)
        kl_d, nc_d = rt_mod.sync_mod.compute_do_no_harm_top32_kl(ls_d, lr_d, k_inp, k_att, top_k=KL_TOP_K)
        kl_par_diff = float((kl_c - kl_d).abs().item())
        assert nc_c == nc_d and kl_par_diff < 5e-3, f"GPU KL parity FAIL: {nc_c} vs {nc_d}, diff={kl_par_diff}"
        del p_inp, p_att, ref_lg, h_last, our_bf16, our_fp32, k_inp, k_att, h_k, h_k_p, lr_d, ls_d
    torch.cuda.empty_cache()
    print(f"[STARTUP PARITY OK] bf16_max={par_bf16:.6f} fp32_max={par_fp32:.5f} kl_diff={kl_par_diff:.6f} (n={nc_c})", flush=True)

    orig_w = snapshot_target_weights(lm)
    dev_ref_cache = build_dev_ref_cache(lm, W_lm, softcap, kl_dv_seqs, pad_id, batch_size=4)
    heads_inspect = list(TARGET_HEADS) + list(INSPECT_EXTRA_HEADS) + list(CTRL_HEADS)

    arm_specs = [
        {"name": "Q_only", "q_heads": TARGET_HEADS, "include_donor_k": False, "delta_file": "delta_Q_only_s101.pt"},
        {"name": "Q_plus_L14K", "q_heads": TARGET_HEADS, "include_donor_k": True, "delta_file": "delta_Q_plus_L14K_s101.pt"},
        {"name": "CTRL_Q_only", "q_heads": CTRL_HEADS, "include_donor_k": False, "delta_file": "delta_CTRL_Q_only_s101.pt"},
    ]

    # --- Train arms (single model copy; toggle patch OFF under inference_mode for exact ref!) ---
    train_logs: dict[str, Any] = {}
    for spec in arm_specs:
        aname = spec["name"]
        dpath = ckpt_dir / spec["delta_file"]
        if dpath.exists() and not args.force_retrain:
            info = apply_gemma_delta_file(lm, orig_w, dpath)
            restore_target_weights(lm, orig_w)
            print(f"[SKIP TRAIN] {aname}: loaded existing {dpath.name} ({info})", flush=True)
            train_logs[aname] = {"skipped_existing": True, "delta_sha256": sha256_file(dpath), **info}
            continue

        ta = time.time()
        restore_target_weights(lm, orig_w)
        set_gemma_attn_impl(model, "sdpa")
        torch.manual_seed(TRAIN_SEED)
        np.random.seed(TRAIN_SEED)
        rng = np.random.default_rng(TRAIN_SEED)

        n_tr = len(tr_ids)
        lk_perm = rng.permutation(n_tr)
        kl_perm = rng.permutation(len(kl_tr_seqs))
        lk_ptr = 0
        kl_ptr = 0

        with sparse_gemma_patch(lm, spec["q_heads"], spec["include_donor_k"], dev) as sp:
            n_trainable = sum(int(p.numel()) for p in sp["params"])
            # Step-0 zero-diff isolation check
            with torch.inference_mode():
                ti_b, ta_b = make_padded_batch(tr_ids[:2], pad_id, dev)
                sp["enabled"] = False
                h0 = lm(input_ids=ti_b, attention_mask=ta_b, use_cache=False).last_hidden_state
                sp["enabled"] = True
                h1 = lm(input_ids=ti_b, attention_mask=ta_b, use_cache=False).last_hidden_state
                z_diff = float((h1 - h0).abs().max().item())
                assert z_diff == 0.0, f"Step-0 isolation FAIL: {z_diff}"
                del ti_b, ta_b, h0, h1

            opt = torch.optim.AdamW(sp["params"], lr=LR, weight_decay=WEIGHT_DECAY)
            hist = []
            for step in range(1, STEPS + 1):
                if step <= WARMUP:
                    cur_lr = LR * (step / float(WARMUP))
                else:
                    prog = (step - WARMUP) / float(STEPS - WARMUP)
                    cur_lr = LR * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr

                opt.zero_grad(set_to_none=True)
                s_ce = 0.0
                s_kl = 0.0
                s_nc = 0

                for _ga in range(GRAD_ACCUM):
                    # 1. Lookup CE micro-batch
                    if lk_ptr + LOOKUP_MB > n_tr:
                        lk_perm = rng.permutation(n_tr)
                        lk_ptr = 0
                    b_idx = lk_perm[lk_ptr : lk_ptr + LOOKUP_MB].tolist()
                    lk_ptr += LOOKUP_MB
                    seqs_l = [tr_ids[g] for g in b_idx]
                    inp_l, att_l = make_padded_batch(seqs_l, pad_id, dev)
                    lp_l = torch.tensor([len(s) - 1 for s in seqs_l], dtype=torch.long, device=dev)
                    ans_t = torch.tensor([tr_ans[g] for g in b_idx], dtype=torch.long, device=dev)

                    sp["enabled"] = True
                    hs_l = lm(input_ids=inp_l, attention_mask=att_l, use_cache=False).last_hidden_state
                    h_r = hs_l[torch.arange(LOOKUP_MB, device=dev), lp_l, :]
                    lg_r = apply_softcap(F.linear(h_r.to(W_lm.dtype), W_lm).float(), softcap)
                    l_ce = F.cross_entropy(lg_r, ans_t)
                    s_ce += float(l_ce.item()) / GRAD_ACCUM
                    (l_ce / float(GRAD_ACCUM)).backward()
                    del inp_l, att_l, hs_l, h_r, lg_r, l_ce

                    # 2. Ordinary-text top-32 KL anchor micro-batch (single copy: toggle OFF for ref!)
                    if kl_ptr + KL_MB > len(kl_tr_seqs):
                        kl_perm = rng.permutation(len(kl_tr_seqs))
                        kl_ptr = 0
                    k_idx = kl_perm[kl_ptr : kl_ptr + KL_MB].tolist()
                    kl_ptr += KL_MB
                    inp_k, att_k = make_padded_batch([kl_tr_seqs[g] for g in k_idx], pad_id, dev)
                    sp["enabled"] = False
                    with torch.inference_mode():
                        hr_k = lm(input_ids=inp_k, attention_mask=att_k, use_cache=False).last_hidden_state.detach()
                    sp["enabled"] = True
                    hs_k = lm(input_ids=inp_k, attention_mask=att_k, use_cache=False).last_hidden_state
                    l_kl, nc = chunked_top32_kl_gemma(hs_k, hr_k, W_lm, softcap, inp_k, att_k, top_k=KL_TOP_K)
                    s_kl += float(l_kl.item()) / GRAD_ACCUM
                    s_nc += nc
                    ((LAMBDA_KL * l_kl) / float(GRAD_ACCUM)).backward()
                    del inp_k, att_k, hr_k, hs_k, l_kl

                gn = float(torch.nn.utils.clip_grad_norm_(sp["params"], GRAD_CLIP).item())
                opt.step()

                if step in (1, 50, 100, 200, 300, 400, 500):
                    row = {
                        "step": step,
                        "lr": round(cur_lr, 7),
                        "ce": round(s_ce, 4),
                        "kl": round(s_kl, 5),
                        "n_kl_tok": int(s_nc),
                        "gnorm": round(gn, 4),
                        "el_s": round(time.time() - ta, 1),
                    }
                    hist.append(row)
                    print(f"  [{aname}] step={step:3d}/500 ce={s_ce:.4f} kl={s_kl:.5f} gn={gn:.3f} ({row['el_s']}s)", flush=True)

            # Verify hooked vs weight-merged parity before saving
            with torch.inference_mode():
                pi, pa = make_padded_batch(st_ids[:4], pad_id, dev)
                sp["enabled"] = True
                h_hook = lm(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state[:, -1, :].float()
                payload = {
                    "arm": aname,
                    "seed": TRAIN_SEED,
                    "base_rev": GEMMA_E2B_REV,
                    "script_sha256": script_sha,
                    "q_heads": list(spec["q_heads"]),
                    "has_donor_k": bool(spec["include_donor_k"]),
                    "dq": {f"{li}:{hi}": p.detach().cpu().float() for (li, hi), p in sp["dq"].items()},
                }
                if sp["dk_donor"] is not None:
                    payload["dk_donor"] = sp["dk_donor"].detach().cpu().float()
                torch.save(payload, dpath)

        m_info = apply_gemma_delta_file(lm, orig_w, dpath)
        with torch.inference_mode():
            h_merg = lm(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state[:, -1, :].float()
            dh = (h_merg - h_hook).abs()
            merge_par_h = float(dh.max().item())
            merge_par_h_mean = float(dh.mean().item())
            lg_hk = apply_softcap(F.linear(h_hook, W_lm.float()), softcap)
            lg_mg = apply_softcap(F.linear(h_merg, W_lm.float()), softcap)
            merge_par_lg_max = float((lg_mg - lg_hk).abs().max().item())
            merge_par_lg_mean = float((lg_mg - lg_hk).abs().mean().item())
            del pi, pa, h_hook, h_merg, dh, lg_hk, lg_mg
        assert merge_par_h_mean < 0.15 and merge_par_lg_mean < 0.20, (
            f"Merge parity FAIL for {aname}: h_mean={merge_par_h_mean:.5f} lg_mean={merge_par_lg_mean:.5f} h_max={merge_par_h:.5f}"
        )
        restore_target_weights(lm, orig_w)
        peak_gb = round(float(torch.cuda.max_memory_allocated() / (1024 ** 3)), 3)
        torch.cuda.reset_peak_memory_stats()
        dt_a = round(time.time() - ta, 2)
        d_sha = sha256_file(dpath)
        print(f"[TRAIN DONE] {aname}: params={n_trainable} l2={m_info['delta_l2']} h_mean={merge_par_h_mean:.5f} h_max={merge_par_h:.4f} lg_mean={merge_par_lg_mean:.5f} peak={peak_gb}GiB ({dt_a}s)", flush=True)
        train_logs[aname] = {
            "n_params": n_trainable,
            "delta_l2": m_info["delta_l2"],
            "delta_sha256": d_sha,
            "step0_zero_diff": 0.0,
            "merge_hidden_max_diff": round(merge_par_h, 6),
            "merge_hidden_mean_diff": round(merge_par_h_mean, 6),
            "merge_logit_max_diff": round(merge_par_lg_max, 6),
            "merge_logit_mean_diff": round(merge_par_lg_mean, 6),
            "peak_vram_gib": peak_gb,
            "elapsed_sec": dt_a,
            "history": hist,
        }
        gc.collect()
        torch.cuda.empty_cache()

    # --- Evaluate untouched + 3 trained arms ---
    eval_names = ["untouched", "Q_only", "Q_plus_L14K", "CTRL_Q_only"]
    spec_by_name = {s["name"]: s for s in arm_specs}
    results: dict[str, Any] = {}
    s3a_py_nr_hits: dict[str, np.ndarray] = {}
    s2a_py_nr_hits: dict[str, np.ndarray] = {}
    r2_raw_pfix: dict[str, dict[str, np.ndarray]] = {}

    s3a_py_nr_idxs = [i for i, x in enumerate(s3a) if x["layout"] == "python_assign" and not x["is_recent"]]
    s2a_py_nr_idxs = [i for i, x in enumerate(s2a) if x["layout"] == "python_assign" and not x["is_recent"]]
    assert len(s3a_py_nr_idxs) == 160 and len(s2a_py_nr_idxs) == 160

    for aname in eval_names:
        te = time.time()
        if aname == "untouched":
            restore_target_weights(lm, orig_w)
        else:
            apply_gemma_delta_file(lm, orig_w, ckpt_dir / spec_by_name[aname]["delta_file"])
        set_gemma_attn_impl(model, "sdpa")

        top1, cls_lg = eval_fp32_readout_batched(lm, W_lm, softcap, st_ids, pad_id, all_cls, batch_size=32)

        def _sl(k: str) -> tuple[np.ndarray, np.ndarray]:
            i0, i1 = st_slices[k]
            return top1[i0:i1], cls_lg[i0:i1]

        t_s2, _ = _sl("s2a")
        t_s3, _ = _sl("s3a")
        t_l2, _ = _sl("lk2_fresh")
        t_l3, _ = _sl("lk3_fresh")

        s3a_py_nr_hits[aname] = np.array(
            [1.0 if int(t_s3[i]) == digit_tid_by_val[int(s3a[i]["ans_val"])] else 0.0 for i in s3a_py_nr_idxs],
            dtype=np.float64,
        )
        s2a_py_nr_hits[aname] = np.array(
            [1.0 if int(t_s2[i]) == digit_tid_by_val[int(s2a[i]["ans_val"])] else 0.0 for i in s2a_py_nr_idxs],
            dtype=np.float64,
        )

        sc_s2a = score_lookup_breakdown(s2a, t_s2, digit_tid_by_val, digit_set, is_3a=False)
        sc_s3a = score_lookup_breakdown(s3a, t_s3, digit_tid_by_val, digit_set, is_3a=True)
        sc_l2f = score_lookup_breakdown(lk2_fresh, t_l2, digit_tid_by_val, digit_set, is_3a=False)
        sc_l3f = score_lookup_breakdown(lk3_fresh, t_l3, digit_tid_by_val, digit_set, is_3a=True)

        # c2 A3 (all 12 families) + compute_inc A2
        c2_scores: dict[str, Any] = {}
        for k, lst in c2_meta.items():
            tk, ck = _sl(k)
            ha = []
            hr = []
            for j, x in enumerate(lst):
                at = int(gtok.encode(str(x["ans_str"]), add_special_tokens=False)[0])
                ha.append(1.0 if int(tk[j]) == at else 0.0)
                c_tids = [int(gtok.encode(str(cs), add_special_tokens=False)[0]) for cs in x["classes_str"]]
                c_cols = [tid_to_ci[ct] for ct in c_tids]
                pred_c = c_tids[int(np.argmax(ck[j, c_cols]))]
                hr.append(1.0 if pred_c == at else 0.0)
            c2_scores[k] = {
                "n": len(lst),
                "acc_any_token": round(float(np.mean(ha)), 5),
                "acc_restricted": round(float(np.mean(hr)), 5),
            }

        # Scope V1/V2 (py_cmt, py_nocmt, prose)
        scope_scores: dict[str, Any] = {}
        for k, lst in scope_meta.items():
            tk, _ = _sl(k)
            so_r = so_c = so_o = 0
            for j, x in enumerate(lst):
                at = int(gtok.encode(str(x["ans_str"]), add_special_tokens=False)[0])
                ct = int(gtok.encode(str(x["comp_str"]), add_special_tokens=False)[0])
                t = int(tk[j])
                if t == at:
                    so_r += 1
                elif t == ct:
                    so_c += 1
                else:
                    so_o += 1
            n = len(lst)
            scope_scores[k] = {
                "n": n,
                "acc_outer": round(so_r / n, 5),
                "said_inner": round(so_c / n, 5),
                "said_other": round(so_o / n, 5),
            }

        # Attention on s2a & s3a prose_ledger_nr and python_assign_nr
        attn_res: dict[str, Any] = {}
        for ak, (a_ids, a_tpd) in attn_sets.items():
            attn_res[ak] = capture_selected_heads_attn(model, a_ids, a_tpd, heads_inspect, pad_id, batch_size=32)

        # Open-book R2 order shift
        r2_res = eval_r2_order_gemma(lm, W_lm, softcap, r2_probs, bos_id, pad_id, batch_size=16)
        r2_raw_pfix[aname] = r2_res.pop("_p_fix_by_cond")
        r2_res.pop("_hit_by_cond")

        # WT2 NLL & dev KL
        wt2_nll = eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_chunks, t_chunk=64)
        dev_kl = eval_dev_kl_gemma(lm, W_lm, softcap, kl_dv_seqs, dev_ref_cache, pad_id, batch_size=4)

        results[aname] = {
            "s2a": sc_s2a,
            "s3a": sc_s3a,
            "lk2_fresh": sc_l2f,
            "lk3_fresh": sc_l3f,
            "c2": c2_scores,
            "scope": scope_scores,
            "attn_not_recent": attn_res,
            "r2_order": r2_res,
            "wt2_nll": round(float(wt2_nll), 6),
            "dev_kl_top32": round(float(dev_kl), 6),
            "eval_sec": round(time.time() - te, 2),
        }
        p3 = sc_s3a["by_cell"]["python_assign_not_recent"]
        p2 = sc_s2a["by_cell"]["python_assign_not_recent"]
        print(
            f"[EVAL {aname:12s}] 3a_py_nr={p3['said_newest']:.4f}(fst={p3['said_first']:.4f}) "
            f"2a_py_nr={p2['said_newest']:.4f} lk2={sc_l2f['all_1280']['said_newest']:.4f} "
            f"lk3={sc_l3f['all_1280']['said_newest']:.4f} "
            f"cIncA3={c2_scores['c2:compute_inc:A3']['acc_any_token']:.4f} "
            f"V1cmt={scope_scores['scope_V1:py_cmt']['acc_outer']:.4f} "
            f"V1nc={scope_scores['scope_V1:py_nocmt']['acc_outer']:.4f} "
            f"V2nc={scope_scores['scope_V2:py_nocmt']['acc_outer']:.4f} "
            f"wt2={wt2_nll:.5f} devKL={dev_kl:.5f} ({time.time() - te:.1f}s)",
            flush=True,
        )

    # Unload GPU cleanly BEFORE CPU bootstrap CIs!
    del model, lm, layers, lm_head, W_lm, dev_ref_cache
    gc.collect()
    torch.cuda.empty_cache()

    # Paired bootstrap CIs (97.5%) & verdicts
    unt_wt2 = float(results["untouched"]["wt2_nll"])
    unt_3a = float(s3a_py_nr_hits["untouched"].mean())
    ctrl_3a = float(s3a_py_nr_hits["CTRL_Q_only"].mean())

    paired_cis: dict[str, Any] = {}
    verdicts: dict[str, Any] = {}
    for idx, aname in enumerate(["Q_only", "Q_plus_L14K", "CTRL_Q_only"]):
        d_wt2 = float(results[aname]["wt2_nll"]) - unt_wt2
        results[aname]["d_wt2_nll"] = round(d_wt2, 6)
        ci_3a_u = fb_mod.paired_boot_ci_975(s3a_py_nr_hits[aname] - s3a_py_nr_hits["untouched"], n_boot=N_BOOT, seed=SEED_BOOT + idx * 10)
        ci_3a_c = fb_mod.paired_boot_ci_975(s3a_py_nr_hits[aname] - s3a_py_nr_hits["CTRL_Q_only"], n_boot=N_BOOT, seed=SEED_BOOT + idx * 10 + 1)
        ci_2a_u = fb_mod.paired_boot_ci_975(s2a_py_nr_hits[aname] - s2a_py_nr_hits["untouched"], n_boot=N_BOOT, seed=SEED_BOOT + idx * 10 + 2)
        ord_u = r2_raw_pfix["untouched"]["labelled_buggy_first"] - r2_raw_pfix["untouched"]["labelled_fixed_first"]
        ord_a = r2_raw_pfix[aname]["labelled_buggy_first"] - r2_raw_pfix[aname]["labelled_fixed_first"]
        ci_ord = fb_mod.paired_boot_ci_975(ord_a - ord_u, n_boot=N_BOOT, seed=SEED_BOOT + idx * 10 + 3)
        paired_cis[aname] = {
            "s3a_py_nr_vs_unt": ci_3a_u,
            "s3a_py_nr_vs_ctrl": ci_3a_c,
            "s2a_py_nr_vs_unt": ci_2a_u,
            "r2_order_labelled_delta_vs_unt": ci_ord,
        }
        if aname in ("Q_only", "Q_plus_L14K"):
            v = decide_gemma_pilot_verdict(unt_3a, float(s3a_py_nr_hits[aname].mean()), ctrl_3a, d_wt2)
            v["role"] = "primary_arm" if aname == "Q_only" else "secondary_arm_shared_donor_k"
            verdicts[aname] = v

    results["untouched"]["d_wt2_nll"] = 0.0

    report = {
        "status": "OK",
        "experiment": "GEMMA4_E2B_CHOOSER_REPAIR_PILOT_1SEED",
        "pilot_scope_note": "1-seed (s101) descriptive pilot; 3-seed confirmation only if Q_only 3a python_assign_not_recent lift >= +0.10.",
        "independent_lineage_note": "google/gemma-4-E2B is an independent model family/lineage from Qwen3 (unlike Qwen3-0.6B and Qwen3-1.7B, which share head addresses).",
        "authority_ref": "Author Notes 2026-12-06 ~15:20 PT, ~15:30 PT (primary cell locked), ~19:45 PT Item 1e (explicit WORSE) & Item 6.",
        "fp32_readout_note": "Single-token accuracy uses the fp32 read-out, which matches fp64 on 400 of 400 items on 0.6B; the bf16 read-out matches on 379 (bs=32).",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "script_sha256_provenance": {
            "prereg_c2dbdf2_Q_only_train": "4f5aeb5cd955f675ad28a74deeb3baa68c6b41bd4499c78ad99ba1cf47481777",
            "addendum_Q_plus_L14K_CTRL_and_eval": script_sha,
            "note": "Only the post-save merge parity assert was updated for bf16 associative rounding on Gemma-4 abs_max=60.5 residual outlier channels (0 training/loss lines changed; Q_only_s101.pt verified top1=16/16, h_mean=0.031, lg_mean=0.044, reused untouched).",
        },
        "base_model": {
            "hf_id": "google/gemma-4-E2B",
            "revision": GEMMA_E2B_REV,
            "n_layers": 35,
            "d_model": D_MODEL,
            "n_q_heads": 8,
            "n_kv_heads": 1,
            "global_head_dim": GLOBAL_HEAD_DIM,
            "donor_k_layer": DONOR_K_LAYER,
            "kv_shared_layers": "15..34",
            "full_attention_layers": [4, 9, 14, 19, 24, 29, 34],
            "attention_k_eq_v": False,
            "final_logit_softcapping": 30.0,
            "native_bos_id": bos_id,
            "pad_id": pad_id,
        },
        "startup_parity": {
            "bf16_max_abs_diff": round(par_bf16, 6),
            "fp32_max_abs_diff": round(par_fp32, 6),
            "chunked_vs_dense_top32_kl_diff": round(kl_par_diff, 6),
            "kl_parity_n_tok": int(nc_c),
        },
        "heads": {
            "target_choosers": [f"L{l}H{h}" for l, h in TARGET_HEADS],
            "ctrl_full_attn": [f"L{l}H{h}" for l, h in CTRL_HEADS],
            "inspect_extra": [f"L{l}H{h}" for l, h in INSPECT_EXTRA_HEADS],
            "donor_k_layer_shared_by": [14, 19, 24, 29, 34],
        },
        "hyperparams": {
            "train_seed": TRAIN_SEED,
            "train_dataset_seed": rt_mod.SEED_REPAIR_TRAIN,
            "train_n_items": len(tr_items),
            "train_prompts_sha256": tr_prompts_sha,
            "steps": STEPS,
            "warmup": WARMUP,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "grad_clip": GRAD_CLIP,
            "lambda_kl": LAMBDA_KL,
            "kl_top_k": KL_TOP_K,
            "lookup_mb": LOOKUP_MB,
            "kl_mb": KL_MB,
            "grad_accum": GRAD_ACCUM,
            "eff_lookup_bs": LOOKUP_MB * GRAD_ACCUM,
            "eff_kl_bs": KL_MB * GRAD_ACCUM,
            "kl_meta": kl_meta,
            "wt2_chunks": WT2_MAX_CHUNKS,
            "wt2_seq_len": WT2_SEQ_LEN,
            "seed_boot": SEED_BOOT,
            "n_boot": N_BOOT,
        },
        "primary_verdict": verdicts["Q_only"],
        "verdicts": verdicts,
        "paired_ci975": paired_cis,
        "train_logs": train_logs,
        "results": results,
        "elapsed_sec": round(time.time() - t_start, 2),
    }

    out_path.write_text(json.dumps(report, indent=2) + "\n")
    rep_sha = sha256_file(out_path)
    print(f"\n=== VERDICT (Q_only primary): {verdicts['Q_only']['label']} | lift={verdicts['Q_only']['lift_vs_unt']:+.4f} vs_ctrl={verdicts['Q_only']['diff_vs_ctrl']:+.4f} dWT2={verdicts['Q_only']['d_wt2_nll']:+.6f} ===", flush=True)
    print(f"=== VERDICT (Q_plus_L14K)   : {verdicts['Q_plus_L14K']['label']} | lift={verdicts['Q_plus_L14K']['lift_vs_unt']:+.4f} vs_ctrl={verdicts['Q_plus_L14K']['diff_vs_ctrl']:+.4f} dWT2={verdicts['Q_plus_L14K']['d_wt2_nll']:+.6f} ===", flush=True)
    print(f"[DONE] Wrote {out_path.name} ({out_path.stat().st_size / 1024:.1f} KB, sha={rep_sha}) in {report['elapsed_sec']}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument("--hf-hub", type=str, default=str(default_hf_hub()))
    ap.add_argument("--data-dir", type=str, default=str(default_data_dir()))
    ap.add_argument("--ckpt-dir", type=str, default=str(default_ckpt_dir()))
    ap.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    ap.add_argument("--force-retrain", action="store_true")
    args = ap.parse_args()
    if args.mode == "self-test":
        mode_self_test(args)
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
