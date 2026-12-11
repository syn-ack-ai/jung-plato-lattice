#!/usr/bin/env python3
"""
Exploratory Post-BOUNDARY Forward-Only & Zero-Update Gradient Session
Authority:
  - ~11:55 PT Item 3: BOUNDARY forward-only extras (4-chooser attn on compute_inc init_x/'1' + scope V1/V2)
  - ~11:55 PT Item 4: HINT THROUGH THE CHOOSERS + wording dose (0.6B & 1.7B, pred: HINT_USES_CHOOSERS)
  - ~12:05 PT Item 5: compute_inc comment-removal companion (A2 -> A3 4-chooser attn)
  - ~12:42 PT Item 2: AUTOMATIC HEAD PICK (L12-L24 -dL_CE/d_attn(newest), Python vs prose, no weight update;
                      preds: PICK_MATCHES_SEARCH & SHARED_HEADS)
  - ~13:20 PT Item 1: Three zero-training mechanism reads on 0.6B:
                      1a POINTER READ (pred: POINTER_EQUALS_AIM on untouched)
                      1b CARRY DOWN MIX (pred: CARRY_DOWN_COSTLY)
                      1c LOOP L19-L21 x2 vs L10-L12 x2 (pred: no gain without training)
  - ~13:35 PT Item 2a: SAME_ITEMS shared-miss audit on lk2_fresh (20261272) for S2 & T3a (3 seeds)
  - ~13:35 PT Item 3:  Exact dtype + 400/400 top-1 agreement audit (clg_fp32 vs model.logits bf16)

NOTE: From this registration onward, A3 (clean ending, no comment) is the primary look-up form!
Zero prompt/completion text stored. Zero PII. Offline local_files_only=True. bf16, TF32 OFF.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_exploratory_5model_forward_bundle_cuda as fb_mod  # noqa: E402
import run_exploratory_boundary_cuda as bnd_mod  # noqa: E402
import run_exploratory_clean_wording_and_hint_cuda as cw_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402

REV_Q06 = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
REV_Q17 = "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"
CHOOSERS_06 = ((19, 4), (19, 5), (20, 14), (21, 8))
CHOOSERS_17 = ((19, 5), (20, 14), (18, 2), (19, 13), (19, 3), (19, 4))
AUTO_LAYERS = list(range(12, 25))  # L12..L24 inclusive (13 layers)
CARRY_ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
WORDING_DOSE = (
    ("S0_none", None),
    ("final_value", "# final value of {n}"),
    ("current", "# current {n}"),
    ("latest", "# latest {n}"),
    ("bare_name", "# {n}"),
    ("neutral_check", "# check"),
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def add_comment_before_assert(prompt: str, q_ent: str, tmpl: str | None, add_header: bool = False) -> str:
    lines = prompt.split("\n")
    assert lines[-1] == f"assert {q_ent} == ", f"Bad tail: {lines[-1]!r}"
    out = (["# state update"] if add_header else []) + lines[:-1]
    if tmpl is not None:
        out.append(tmpl.format(n=q_ent))
    out.append(lines[-1])
    return "\n".join(out)


def capture_selected_heads_full_probs(
    model: Any,
    id_lists: list[list[int]],
    keep_heads: tuple[tuple[int, int], ...],
    pad_id: int,
    batch_size: int = 32,
) -> list[np.ndarray]:
    """Exact fp32 softmax attention row at t_read for `keep_heads`. Returns list of [len(keep_heads), L_i] float32."""
    import torch
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    N = len(id_lists)
    layers = model.model.layers
    h_to_slot = {lh: i for i, lh in enumerate(keep_heads)}
    by_l: dict[int, list[int]] = {}
    for li, hi in keep_heads:
        by_l.setdefault(li, []).append(hi)

    res: list[np.ndarray] = [np.empty((len(keep_heads), len(id_lists[i])), dtype=np.float32) for i in range(N)]
    cur_bidxs: list[int] = []
    cur_last: Any = None
    cur_lens: list[int] = []

    def _mk(li: int):
        hs_w = by_l[li]
        def _pre(mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            pe = kwargs["position_embeddings"] if "position_embeddings" in kwargs else args[1]
            B, L, _ = hs.shape
            hd = mod.head_dim
            b_ar = torch.arange(B, device=hs.device)
            q = mod.q_norm(mod.q_proj(hs[b_ar, cur_last].unsqueeze(1)).view(B, 1, -1, hd)).transpose(1, 2)
            k = mod.k_norm(mod.k_proj(hs).view(B, L, -1, hd)).transpose(1, 2)
            cos, sin = pe
            cos_l = cos[b_ar, cur_last].unsqueeze(1) if cos.shape[0] == B else cos[:, cur_last, :].transpose(0, 1)
            sin_l = sin[b_ar, cur_last].unsqueeze(1) if sin.shape[0] == B else sin[:, cur_last, :].transpose(0, 1)
            qr, _ = apply_rotary_pos_emb(q, q, cos_l, sin_l)
            _, kr = apply_rotary_pos_emb(k, k, cos, sin)
            ht = torch.tensor(hs_w, dtype=torch.long, device=hs.device)
            kvt = ht // mod.num_key_value_groups
            sc = (torch.matmul(qr.index_select(1, ht).float(), kr.index_select(1, kvt).float().transpose(-2, -1)) * float(mod.scaling)).squeeze(2)
            valid = torch.arange(L, device=hs.device).unsqueeze(0) <= cur_last.unsqueeze(1)
            pr = torch.softmax(sc.masked_fill(~valid.unsqueeze(1), float("-inf")), dim=-1).cpu().numpy()
            for bi, gi in enumerate(cur_bidxs):
                Li = cur_lens[bi]
                for hi_pos, hi in enumerate(hs_w):
                    res[gi][h_to_slot[(li, hi)]] = pr[bi, hi_pos, :Li]
        return _pre

    hooks = [layers[li].self_attn.register_forward_pre_hook(_mk(li), with_kwargs=True) for li in sorted(by_l)]
    order = sorted(range(N), key=lambda i: len(id_lists[i]))
    try:
        with torch.inference_mode():
            for b0 in range(0, N, batch_size):
                bidxs = order[b0 : b0 + batch_size]
                lens = [len(id_lists[i]) for i in bidxs]
                ml = max(lens)
                inp = torch.full((len(bidxs), ml), pad_id, dtype=torch.long, device="cuda")
                am = torch.zeros((len(bidxs), ml), dtype=torch.long, device="cuda")
                for bi, i in enumerate(bidxs):
                    inp[bi, : lens[bi]] = torch.tensor(id_lists[i], dtype=torch.long, device="cuda")
                    am[bi, : lens[bi]] = 1
                cur_bidxs = bidxs
                cur_lens = lens
                cur_last = torch.tensor([L - 1 for L in lens], dtype=torch.long, device="cuda")
                _ = model.model(input_ids=inp, attention_mask=am, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return res


def automatic_head_pick_grad(
    model: Any,
    id_lists: list[list[int]],
    ans_tids: np.ndarray,
    pos_newest: list[int],
    pos_stale: list[int],
    pos_first: list[int],
    pad_id: int,
    layer_list: list[int],
    batch_size: int = 8,
) -> dict[str, np.ndarray]:
    """
    Zero-weight-update gradient of CE loss wrt attention probability at (t_read, pos_newest)
    for every head in `layer_list` via native eager attention `retain_grad()`.
    Returns float64 [len(layer_list), n_q] mean arrays for:
      attn_newest, attn_stale, attn_first, dL_dattn_newest (signed), neg_dL_dattn_newest (higher = increasing attn reduces loss!).
    """
    import torch
    import torch.nn.functional as F

    for p in model.parameters():
        p.requires_grad_(False)
    prev_impl = getattr(model.config, "_attn_implementation", "sdpa")
    model.config._attn_implementation = "eager"
    for ly in model.model.layers:
        ly.self_attn.config._attn_implementation = "eager"

    n_q = int(model.config.num_attention_heads)
    nl = len(layer_list)
    sum_new = np.zeros((nl, n_q), dtype=np.float64)
    sum_stl = np.zeros((nl, n_q), dtype=np.float64)
    sum_fst = np.zeros((nl, n_q), dtype=np.float64)
    sum_grad = np.zeros((nl, n_q), dtype=np.float64)
    sum_abs_grad = np.zeros((nl, n_q), dtype=np.float64)
    N = len(id_lists)

    # Temporarily enable requires_grad on input embeddings so autograd flows through attn_weights (zero parameter grads!)
    saved_aw: dict[int, Any] = {}

    def _mk_post(slot: int):
        def _post(_mod: Any, _args: Any, ret: Any) -> None:
            aw = ret[1]
            assert aw is not None and aw.requires_grad, "Eager attn_weights must require_grad!"
            aw.retain_grad()
            saved_aw[slot] = aw
        return _post

    hooks = [model.model.layers[li].self_attn.register_forward_hook(_mk_post(si)) for si, li in enumerate(layer_list)]
    try:
        for b0 in range(0, N, batch_size):
            bidxs = list(range(b0, min(N, b0 + batch_size)))
            B = len(bidxs)
            lens = [len(id_lists[i]) for i in bidxs]
            ml = max(lens)
            inp = torch.full((B, ml), pad_id, dtype=torch.long, device="cuda")
            am = torch.zeros((B, ml), dtype=torch.long, device="cuda")
            for bi, i in enumerate(bidxs):
                inp[bi, : lens[bi]] = torch.tensor(id_lists[i], dtype=torch.long, device="cuda")
                am[bi, : lens[bi]] = 1
            emb = model.model.embed_tokens(inp).detach().requires_grad_(True)
            saved_aw.clear()
            out_h = model.model(inputs_embeds=emb, attention_mask=am, use_cache=False).last_hidden_state
            last = torch.tensor([L - 1 for L in lens], dtype=torch.long, device="cuda")
            b_ar = torch.arange(B, device="cuda")
            lg = model.lm_head(out_h[b_ar, last]).float()  # [B, V]
            tgt = torch.tensor([int(ans_tids[i]) for i in bidxs], dtype=torch.long, device="cuda")
            # Sum CE over batch so per-item gradient d(L_i)/d(attn_i) has exact 1/1 scale (then average over N!)
            loss = F.cross_entropy(lg, tgt, reduction="sum")
            loss.backward()

            pn = torch.tensor([pos_newest[i] for i in bidxs], dtype=torch.long, device="cuda")
            ps = torch.tensor([pos_stale[i] for i in bidxs], dtype=torch.long, device="cuda")
            pf = torch.tensor([pos_first[i] for i in bidxs], dtype=torch.long, device="cuda")
            for si in range(nl):
                aw = saved_aw[si]
                g = aw.grad
                assert g is not None
                row_a = aw.detach()[b_ar, :, last, :].float()  # [B, n_q, ml]
                row_g = g.detach()[b_ar, :, last, :].float()   # [B, n_q, ml]
                sum_new[si] += row_a.gather(2, pn.view(B, 1, 1).expand(B, n_q, 1)).squeeze(2).sum(dim=0).cpu().numpy()
                sum_stl[si] += row_a.gather(2, ps.view(B, 1, 1).expand(B, n_q, 1)).squeeze(2).sum(dim=0).cpu().numpy()
                sum_fst[si] += row_a.gather(2, pf.view(B, 1, 1).expand(B, n_q, 1)).squeeze(2).sum(dim=0).cpu().numpy()
                gn = row_g.gather(2, pn.view(B, 1, 1).expand(B, n_q, 1)).squeeze(2).cpu().numpy()
                sum_grad[si] += gn.sum(axis=0)
                sum_abs_grad[si] += np.abs(gn).sum(axis=0)
            saved_aw.clear()
            del emb, out_h, lg, loss
    finally:
        for h in hooks:
            h.remove()
        model.config._attn_implementation = prev_impl
        for ly in model.model.layers:
            ly.self_attn.config._attn_implementation = prev_impl
        torch.cuda.empty_cache()

    return {
        "attn_newest": sum_new / float(N),
        "attn_stale": sum_stl / float(N),
        "attn_first": sum_fst / float(N),
        "dL_dattn_newest": sum_grad / float(N),
        "neg_dL_dattn_newest": (-sum_grad) / float(N),
        "abs_dL_dattn_newest": sum_abs_grad / float(N),
    }


def eval_wt2_nll_carry_and_loop(
    model: Any,
    tok: Any,
    wt2_lines: list[str],
    mode: str,
    alpha: float = 0.0,
    loop_range: tuple[int, int] | None = None,
    max_chunks: int = 32,
    seq_len: int = 512,
) -> float:
    """Exact sliding-window next-token NLL on WikiText-2 test (fixed chunks for fast, paired comparison across a / loop)."""
    import torch
    import torch.nn.functional as F

    # Use first `max_chunks * seq_len` tokens (= 16,384 tokens across WT2 test, zero mismatch with paired baseline a=0!)
    text = "\n\n".join(x for x in wt2_lines if x.strip())
    all_ids = tok.encode(text, add_special_tokens=False)
    chunks = [all_ids[i : i + seq_len] for i in range(0, min(len(all_ids) - seq_len, max_chunks * seq_len), seq_len)]
    norm = model.model.norm
    W = model.lm_head.weight
    lm = model.model
    layers = lm.layers

    tot_nll = 0.0
    tot_tok = 0
    with torch.inference_mode():
        for ch in chunks:
            inp = torch.tensor([ch], dtype=torch.long, device="cuda")
            if mode == "carry":
                h22_buf = []
                def _cap21(_m, _a, out):
                    h22_buf.append((out[0] if isinstance(out, tuple) else out).detach())
                hk = layers[21].register_forward_hook(_cap21)
                try:
                    h_fin = lm(input_ids=inp, use_cache=False).last_hidden_state[0, :-1]  # post-norm [T-1, D]
                finally:
                    hk.remove()
                h22 = norm(h22_buf[0][0, :-1])  # post-norm state 22 [T-1, D]
                # Chunked exact fp32 CE over T-1 in pieces of 128
                tgt = inp[0, 1:]
                for t0 in range(0, h_fin.shape[0], 128):
                    t1 = min(h_fin.shape[0], t0 + 128)
                    lg_f = torch.matmul(h_fin[t0:t1].float(), W.float().T)
                    if alpha > 0.0:
                        lg_22 = torch.matmul(h22[t0:t1].float(), W.float().T)
                        lg_m = (1.0 - alpha) * lg_f + alpha * lg_22
                    else:
                        lg_m = lg_f
                    tot_nll += float(F.cross_entropy(lg_m, tgt[t0:t1], reduction="sum").item())
                    tot_tok += int(t1 - t0)
            elif mode == "loop":
                lo, hi = loop_range
                hs = lm.embed_tokens(inp)
                pos_ids = torch.arange(hs.shape[1], device="cuda").unsqueeze(0)
                pe = lm.rotary_emb(hs, pos_ids)
                for li in range(len(layers)):
                    hs = layers[li](hs, attention_mask=None, position_ids=pos_ids, position_embeddings=pe, use_cache=False)
                    if isinstance(hs, tuple):
                        hs = hs[0]
                    if li == hi:
                        for lj in range(lo, hi + 1):
                            hs = layers[lj](hs, attention_mask=None, position_ids=pos_ids, position_embeddings=pe, use_cache=False)
                            if isinstance(hs, tuple):
                                hs = hs[0]
                hf = norm(hs[0, :-1])
                tgt = inp[0, 1:]
                for t0 in range(0, hf.shape[0], 128):
                    t1 = min(hf.shape[0], t0 + 128)
                    lg = torch.matmul(hf[t0:t1].float(), W.float().T)
                    tot_nll += float(F.cross_entropy(lg, tgt[t0:t1], reduction="sum").item())
                    tot_tok += int(t1 - t0)
            else:
                raise ValueError(mode)
    return round(tot_nll / float(tot_tok), 6)


def eval_loop_single_token(
    model: Any,
    id_lists: list[list[int]],
    pad_id: int,
    loop_range: tuple[int, int] | None,
    batch_size: int = 32,
) -> np.ndarray:
    """Exact fp32 top-1 with layers [lo..hi] executed twice (shared weights); loop_range=None = clean parity check."""
    import torch

    lm = model.model
    layers = lm.layers
    norm = lm.norm
    W = lm.lm_head.weight if hasattr(lm, "lm_head") else model.lm_head.weight
    V_tot = int(W.shape[0])
    N = len(id_lists)
    out = np.empty(N, dtype=np.int32)
    order = sorted(range(N), key=lambda i: len(id_lists[i]))
    with torch.inference_mode():
        for b0 in range(0, N, batch_size):
            bidxs = order[b0 : b0 + batch_size]
            lens = [len(id_lists[i]) for i in bidxs]
            ml = max(lens)
            inp = torch.full((len(bidxs), ml), pad_id, dtype=torch.long, device="cuda")
            am = torch.zeros((len(bidxs), ml), dtype=torch.long, device="cuda")
            for bi, i in enumerate(bidxs):
                inp[bi, : lens[bi]] = torch.tensor(id_lists[i], dtype=torch.long, device="cuda")
                am[bi, : lens[bi]] = 1
            hs = lm.embed_tokens(inp)
            pos_ids = torch.arange(ml, device="cuda").unsqueeze(0)
            pe = lm.rotary_emb(hs, pos_ids)
            # Build explicit 4D additive causal + padding mask for direct decoder layer calls!
            causal = torch.triu(torch.full((ml, ml), float("-inf"), dtype=hs.dtype, device="cuda"), diagonal=1)
            pad_m = (1.0 - am.to(hs.dtype)) * float("-inf")
            pad_m = torch.where(am == 1, torch.zeros_like(pad_m), torch.full_like(pad_m, float("-inf")))
            mask4d = causal.view(1, 1, ml, ml) + pad_m.view(len(bidxs), 1, 1, ml)
            for li in range(len(layers)):
                hs = layers[li](hs, attention_mask=mask4d, position_ids=pos_ids, position_embeddings=pe, use_cache=False)
                if isinstance(hs, tuple):
                    hs = hs[0]
                if loop_range is not None and li == loop_range[1]:
                    for lj in range(loop_range[0], loop_range[1] + 1):
                        hs = layers[lj](hs, attention_mask=mask4d, position_ids=pos_ids, position_embeddings=pe, use_cache=False)
                        if isinstance(hs, tuple):
                            hs = hs[0]
            last = torch.tensor([L - 1 for L in lens], dtype=torch.long, device="cuda")
            vn = norm(hs[torch.arange(len(bidxs), device="cuda"), last]).float()
            bv = torch.full((len(bidxs),), float("-inf"), dtype=torch.float32, device="cuda")
            bi_t = torch.zeros((len(bidxs),), dtype=torch.long, device="cuda")
            for v0 in range(0, V_tot, 32768):
                v1 = min(V_tot, v0 + 32768)
                mv, mi = torch.matmul(vn, W[v0:v1].float().T).max(dim=-1)
                u = mv > bv
                bv = torch.where(u, mv, bv)
                bi_t = torch.where(u, mi + v0, bi_t)
            out[bidxs] = bi_t.cpu().numpy().astype(np.int32)
    return out


def eval_carry_down_states(
    model: Any,
    id_lists: list[list[int]],
    pad_id: int,
    alphas: tuple[float, ...],
    batch_size: int = 64,
) -> dict[float, np.ndarray]:
    """Return exact chunked fp32 argmax of (1-a)*lg_28 + a*lg_22 for every a in `alphas`."""
    import torch

    lm = model.model
    layers = lm.layers
    norm = lm.norm
    W = model.lm_head.weight
    V_tot = int(W.shape[0])
    N = len(id_lists)
    out = {a: np.empty(N, dtype=np.int32) for a in alphas}
    order = sorted(range(N), key=lambda i: len(id_lists[i]))
    h22_b: list[Any] = []
    def _cap(_m, _a, ret):
        h22_b.append((ret[0] if isinstance(ret, tuple) else ret).detach())
    hk = layers[21].register_forward_hook(_cap)
    try:
        with torch.inference_mode():
            for b0 in range(0, N, batch_size):
                bidxs = order[b0 : b0 + batch_size]
                B = len(bidxs)
                lens = [len(id_lists[i]) for i in bidxs]
                ml = max(lens)
                inp = torch.full((B, ml), pad_id, dtype=torch.long, device="cuda")
                am = torch.zeros((B, ml), dtype=torch.long, device="cuda")
                for bi, i in enumerate(bidxs):
                    inp[bi, : lens[bi]] = torch.tensor(id_lists[i], dtype=torch.long, device="cuda")
                    am[bi, : lens[bi]] = 1
                h22_b.clear()
                hf_all = lm(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state
                last = torch.tensor([L - 1 for L in lens], dtype=torch.long, device="cuda")
                b_ar = torch.arange(B, device="cuda")
                v28 = hf_all[b_ar, last].float()
                v22 = norm(h22_b[0][b_ar, last]).float()
                bvs = {a: torch.full((B,), float("-inf"), dtype=torch.float32, device="cuda") for a in alphas}
                bis = {a: torch.zeros((B,), dtype=torch.long, device="cuda") for a in alphas}
                for v0 in range(0, V_tot, 32768):
                    v1 = min(V_tot, v0 + 32768)
                    Wt = W[v0:v1].float().T
                    l28 = torch.matmul(v28, Wt)
                    l22 = torch.matmul(v22, Wt)
                    for a in alphas:
                        lmix = l28 if a == 0.0 else (l22 if a == 1.0 else (1.0 - a) * l28 + a * l22)
                        mv, mi = lmix.max(dim=-1)
                        u = mv > bvs[a]
                        bvs[a] = torch.where(u, mv, bvs[a])
                        bis[a] = torch.where(u, mi + v0, bis[a])
                for a in alphas:
                    out[a][bidxs] = bis[a].cpu().numpy().astype(np.int32)
    finally:
        hk.remove()
    return out


def mode_self_test() -> None:
    t0 = time.time()
    p = "a = 1\nb = 2\na = 3\nassert a == "
    assert add_comment_before_assert(p, "a", "# final value of {n}").endswith("# final value of a\nassert a == ")
    assert add_comment_before_assert(p, "a", "# check").endswith("# check\nassert a == ")
    assert add_comment_before_assert(p, "a", None) == p
    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "script_sha256": sha256_file(Path(__file__)),
        "elapsed_sec": round(time.time() - t0, 3),
    }))


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()

    hf_hub = Path(args.hf_hub_dir)
    ckpt_dir = Path(args.ckpt_dir)
    data_dir = Path(args.data_dir)
    out_p = Path(args.out_json)
    snap_06 = hf_hub / f"models--Qwen--Qwen3-0.6B-Base/snapshots/{REV_Q06}"
    snap_17 = hf_hub / f"models--Qwen--Qwen3-1.7B-Base/snapshots/{REV_Q17}"

    tok = AutoTokenizer.from_pretrained(str(snap_06), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    d10_tids = np.array([int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)], dtype=np.int32)
    d10_set = set(int(x) for x in d10_tids.tolist())
    tid_to_digit = {int(d10_tids[d]): str(d) for d in range(10)}
    all_d10 = d10_tids.tolist()

    # Datasets
    cd = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_DISC, n_per_form=160)
    cc = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_CONF, n_per_form=160)
    rw = gc_mod.generate_census_dataset(seed=20261266, n_per_form=160)
    prior_c = {it["prompt"] for sp in (cd, cc, rw) for f in gc_mod.FAMILIES_12 for fm in ("A", "B") for it in sp[f][fm]}
    c2 = gc_mod.generate_census_dataset(seed=bnd_mod.SEED_CENSUS_CONF2, n_per_form=160, exclude_prompts=prior_c)
    scope_ds = fb_mod.generate_scope_v1_v2(
        fb_mod.SEED_SCOPE, fb_mod.N_SCOPE_PER_CELL,
        {it["prompt"] for sp in (cd, cc) for f in gc_mod.FAMILIES_12 for fm in ("A", "B") for it in sp[f][fm]}
        | {it["prompt"] for f in ("lookup_2assign", "lookup_3assign", "compute_inc") for fm in ("A", "B") for it in rw[f][fm]},
    )
    lk2_fresh = rt_mod.base_mod.generate_lookup_dataset(seed=bnd_mod.SEED_LOOKUP_2A_FRESH, n_per_cell=160)
    tu_items = rt_mod.base_mod.generate_lookup_dataset(seed=rt_mod.SEED_REPAIR_TUNE, n_per_cell=rt_mod.N_PER_CELL_TUNE)
    s2_all = gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=160)
    s3_all = gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=160)
    s2_py_nr = [x for x in s2_all if x["layout"] == "python_assign" and not x["is_recent"]]
    s3_py_nr = [x for x in s3_all if x["layout"] == "python_assign" and not x["is_recent"]]
    s2_pr_nr = [x for x in s2_all if x["layout"] == "prose_ledger" and not x["is_recent"]]
    s3_pr_nr = [x for x in s3_all if x["layout"] == "prose_ledger" and not x["is_recent"]]
    wt2_lines = json.loads((data_dir / "wikitext2_raw_test.json").read_text())

    def _loc_s2(its: list[dict[str, Any]], prompt_override: list[str] | None = None):
        ps = prompt_override if prompt_override is not None else [x["prompt"] for x in its]
        ids = [tok.encode(p, add_special_tokens=True) for p in ps]
        pn, ps_l, pf = [], [], []
        for it, p in zip(its, ps):
            # If header '# state update\n' prepended, offset shifts! Locate exact offset safely.
            off = p.find(it["prompt"].split("\n")[0])
            assert off >= 0
            sl = it["spans"][int(it["k_ans"])]
            ss = it["spans"][int(it["stale_stmt_idxs"][0])]
            pn.append(fb_mod.locate_single_char_tok(tok, p, off + int(sl["val_s"]), off + int(sl["val_e"]), str(it["ans_val"])))
            pst = fb_mod.locate_single_char_tok(tok, p, off + int(ss["val_s"]), off + int(ss["val_e"]), str(it["stale_vals"][0]))
            ps_l.append(pst)
            pf.append(pst)
        ans_t = np.array([int(d10_tids[int(x["ans_val"])]) for x in its], dtype=np.int32)
        return ids, ans_t, pn, ps_l, pf

    def _loc_s3(its: list[dict[str, Any]], prompt_override: list[str] | None = None):
        ps = prompt_override if prompt_override is not None else [x["prompt"] for x in its]
        ids = [tok.encode(p, add_special_tokens=True) for p in ps]
        pn, pm, pf = [], [], []
        for it, p in zip(its, ps):
            off = p.find(it["prompt"].split("\n")[0])
            assert off >= 0
            sl = it["spans"][int(it["k_ans"])]
            s_idxs = sorted(int(k) for k in it["stale_stmt_idxs"])
            s_first, s_mid = it["spans"][s_idxs[0]], it["spans"][s_idxs[1]]
            pn.append(fb_mod.locate_single_char_tok(tok, p, off + int(sl["val_s"]), off + int(sl["val_e"]), str(it["ans_val"])))
            pf.append(fb_mod.locate_single_char_tok(tok, p, off + int(s_first["val_s"]), off + int(s_first["val_e"]), str(it["val_first"])))
            pm.append(fb_mod.locate_single_char_tok(tok, p, off + int(s_mid["val_s"]), off + int(s_mid["val_e"]), str(it["val_mid"])))
        ans_t = np.array([int(d10_tids[int(x["ans_val"])]) for x in its], dtype=np.int32)
        return ids, ans_t, pn, pm, pf

    # =========================================================================
    # GPU PASS 1: Qwen3-0.6B-Base
    # =========================================================================
    print("==================== [GPU 1] Qwen3-0.6B-Base ====================", flush=True)
    m06 = AutoModelForCausalLM.from_pretrained(str(snap_06), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to("cuda").eval()
    base_sd = {k: v.detach().cpu().clone() for k, v in m06.state_dict().items()}

    # (A) ~13:35 PT Item 3: exact 400/400 top-1 agreement & dtype audit
    tu_ids = [tok.encode(x["prompt"], add_special_tokens=True) for x in tu_items]
    ft_fp32, clg_fp32 = bnd_mod.eval_final_fp32_batched(m06, tu_ids, pad_id, all_d10, batch_size=64)
    ft_bf16 = np.empty(len(tu_ids), dtype=np.int32)
    clg_bf16 = np.empty((len(tu_ids), 10), dtype=np.float32)
    d10_tc = torch.tensor(all_d10, dtype=torch.long, device="cuda")
    with torch.inference_mode():
        for b0 in range(0, len(tu_ids), 64):
            sub = tu_ids[b0 : b0 + 64]
            lens = [len(x) for x in sub]
            ml = max(lens)
            inp = torch.full((len(sub), ml), pad_id, dtype=torch.long, device="cuda")
            am = torch.zeros((len(sub), ml), dtype=torch.long, device="cuda")
            for bi, x in enumerate(sub):
                inp[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device="cuda")
                am[bi, : len(x)] = 1
            lg = m06(input_ids=inp, attention_mask=am, use_cache=False).logits
            last = torch.tensor([L - 1 for L in lens], dtype=torch.long, device="cuda")
            row = lg[torch.arange(len(sub), device="cuda"), last]
            ft_bf16[b0 : b0 + len(sub)] = row.argmax(dim=-1).cpu().numpy().astype(np.int32)
            clg_bf16[b0 : b0 + len(sub)] = row.index_select(1, d10_tc).float().cpu().numpy()
    parity_audit = {
        "n_items": len(tu_ids),
        "clg_fp32_dtype": "bfloat16 last_hidden_state cast to float32 x bfloat16 lm_head.weight cast to float32 (fp32 matmul)",
        "model_logits_dtype": "bfloat16 last_hidden_state x bfloat16 lm_head.weight (bf16 matmul, then cast to float32)",
        "max_abs_diff_d10_all400": round(float(np.max(np.abs(clg_fp32 - clg_bf16))), 5),
        "mean_abs_diff_d10_all400": round(float(np.mean(np.abs(clg_fp32 - clg_bf16))), 5),
        "top1_full_vocab_agree_count": int((ft_fp32 == ft_bf16).sum()),
        "top1_full_vocab_agree_share": round(float((ft_fp32 == ft_bf16).mean()), 5),
        "top1_d10_agree_share": round(float((np.argmax(clg_fp32, axis=1) == np.argmax(clg_bf16, axis=1)).mean()), 5),
    }
    print("  [PARITY 400]", parity_audit, flush=True)

    # (B) ~11:55 PT Item 4: HINT THROUGH THE CHOOSERS (0.6B untouched) + wording dose
    def _run_hint_choosers(mm: Any, keep_h: tuple[tuple[int, int], ...], mtag: str) -> dict[str, Any]:
        h_out: dict[str, Any] = {"heads": [f"L{l}H{h}" for l, h in keep_h], "s2_py_nr": {}, "s3_py_nr": {}}
        for sk, its, loc_fn in (("s2_py_nr", s2_py_nr, _loc_s2), ("s3_py_nr", s3_py_nr, _loc_s3)):
            conds = list(WORDING_DOSE) + [("S_plusplus", "# final value of {n}")]
            for cname, tmpl in conds:
                add_hdr = (cname == "S_plusplus")
                ps = [add_comment_before_assert(x["prompt"], x["query_ent"], tmpl, add_header=add_hdr) for x in its]
                ids, ans_t, pn, pm_or_s, pf = loc_fn(its, ps)
                ft1, _ = bnd_mod.eval_final_fp32_batched(mm, ids, pad_id, all_d10, batch_size=32)
                pr_list = capture_selected_heads_full_probs(mm, ids, keep_h, pad_id, batch_size=32)
                per_h = {}
                for hi, (l_, h_) in enumerate(keep_h):
                    an = float(np.mean([pr_list[i][hi, pn[i]] for i in range(len(its))]))
                    af = float(np.mean([pr_list[i][hi, pf[i]] for i in range(len(its))]))
                    am_v = float(np.mean([pr_list[i][hi, pm_or_s[i]] for i in range(len(its))]))
                    rec_h = {"newest": round(an, 5), "first": round(af, 5)}
                    if sk == "s3_py_nr":
                        rec_h["mid"] = round(am_v, 5)
                    per_h[f"L{l_}H{h_}"] = rec_h
                acc = float((ft1 == ans_t).mean())
                l19_pair_new = None
                if (19, 4) in keep_h and (19, 5) in keep_h:
                    l19_pair_new = round(0.5 * (per_h["L19H4"]["newest"] + per_h["L19H5"]["newest"]), 5)
                h_out[sk][cname] = {"acc_any": round(acc, 5), "L19_pair_mean_newest": l19_pair_new, "per_head": per_h}
        print(f"  [HINT {mtag}] 2a S0={h_out['s2_py_nr']['S0_none']['acc_any']:.3f}(L19={h_out['s2_py_nr']['S0_none']['L19_pair_mean_newest']}) -> S+={h_out['s2_py_nr']['final_value']['acc_any']:.3f}(L19={h_out['s2_py_nr']['final_value']['L19_pair_mean_newest']}) S++={h_out['s2_py_nr']['S_plusplus']['acc_any']:.3f}(L19={h_out['s2_py_nr']['S_plusplus']['L19_pair_mean_newest']})", flush=True)
        print(f"  [HINT {mtag}] 3a S0={h_out['s3_py_nr']['S0_none']['acc_any']:.3f}(L19={h_out['s3_py_nr']['S0_none']['L19_pair_mean_newest']}) -> S+={h_out['s3_py_nr']['final_value']['acc_any']:.3f}(L19={h_out['s3_py_nr']['final_value']['L19_pair_mean_newest']})", flush=True)
        return h_out

    hint_06 = _run_hint_choosers(m06, CHOOSERS_06, "0.6B")
    d2_l19 = hint_06["s2_py_nr"]["final_value"]["L19_pair_mean_newest"] - hint_06["s2_py_nr"]["S0_none"]["L19_pair_mean_newest"]
    d3_l19 = hint_06["s3_py_nr"]["final_value"]["L19_pair_mean_newest"] - hint_06["s3_py_nr"]["S0_none"]["L19_pair_mean_newest"]
    d2_pp = hint_06["s2_py_nr"]["S_plusplus"]["L19_pair_mean_newest"] - hint_06["s2_py_nr"]["S0_none"]["L19_pair_mean_newest"]
    def _hint_lbl(dl: float, dacc: float) -> str:
        if dl >= 0.20:
            return "HINT_USES_CHOOSERS"
        if dl < 0.05 and dacc >= 0.10:
            return "HINT_USES_ANOTHER_ROUTE"
        return "MIXED"
    hint_reading_2a = _hint_lbl(d2_l19, hint_06["s2_py_nr"]["final_value"]["acc_any"] - hint_06["s2_py_nr"]["S0_none"]["acc_any"])
    hint_reading_3a = _hint_lbl(d3_l19, hint_06["s3_py_nr"]["final_value"]["acc_any"] - hint_06["s3_py_nr"]["S0_none"]["acc_any"])

    # (C) ~12:42 PT Item 2: AUTOMATIC HEAD PICK (0.6B untouched, zero weight update!)
    def _run_autopick(mm: Any, mtag: str, ref_set: set[tuple[int, int]], bs: int = 8) -> dict[str, Any]:
        # Combine 2a + 3a (160 + 160 = 320 items each) for Python & Prose separately, plus report 2a & 3a individually!
        res_m: dict[str, Any] = {}
        for dom, i2, i3 in (("python", s2_py_nr, s3_py_nr), ("prose", s2_pr_nr, s3_pr_nr)):
            id2, a2, pn2, ps2, pf2 = _loc_s2(i2)
            id3, a3, pn3, pm3, pf3 = _loc_s3(i3)
            g2 = automatic_head_pick_grad(mm, id2, a2, pn2, ps2, pf2, pad_id, AUTO_LAYERS, batch_size=bs)
            g3 = automatic_head_pick_grad(mm, id3, a3, pn3, pm3, pf3, pad_id, AUTO_LAYERS, batch_size=bs)
            comb_neg = 0.5 * (g2["neg_dL_dattn_newest"] + g3["neg_dL_dattn_newest"])
            comb_new = 0.5 * (g2["attn_newest"] + g3["attn_newest"])
            comb_stl = 0.5 * (g2["attn_stale"] + g3["attn_stale"])
            comb_fst = 0.5 * (g2["attn_first"] + g3["attn_first"])
            n_q = comb_neg.shape[1]
            rows = []
            for si, li in enumerate(AUTO_LAYERS):
                for hi in range(n_q):
                    rows.append({
                        "head": f"L{li}H{hi}", "layer": li, "h": hi,
                        "neg_dL_dattn_newest": round(float(comb_neg[si, hi]), 5),
                        "neg_dL_2a": round(float(g2["neg_dL_dattn_newest"][si, hi]), 5),
                        "neg_dL_3a": round(float(g3["neg_dL_dattn_newest"][si, hi]), 5),
                        "abs_dL_2a": round(float(g2["abs_dL_dattn_newest"][si, hi]), 5),
                        "attn_newest": round(float(comb_new[si, hi]), 5),
                        "attn_stale_or_mid": round(float(comb_stl[si, hi]), 5),
                        "attn_first": round(float(comb_fst[si, hi]), 5),
                        "in_ref_set": bool((li, hi) in ref_set),
                    })
            rows.sort(key=lambda x: -x["neg_dL_dattn_newest"])
            res_m[dom] = {"top16_by_neg_grad": rows[:16], "top8_heads": [x["head"] for x in rows[:8]], "n_heads_ranked": len(rows)}
        py8 = set(res_m["python"]["top8_heads"])
        pr8 = set(res_m["prose"]["top8_heads"])
        ref_names = {f"L{l}H{h}" for l, h in ref_set}
        ov_ref = len(py8 & ref_names)
        ov_dom = len(py8 & pr8)
        pick_r = "PICK_MATCHES_SEARCH" if ov_ref >= 3 else "PICK_DIFFERS"
        share_r = "SHARED_HEADS" if ov_dom >= 5 else ("SEPARATE_ROUTES" if ov_dom <= 2 else "MIXED")
        res_m["summary"] = {
            "ref_heads": sorted(ref_names),
            "python_top8_overlap_ref": ov_ref,
            "python_top8_matched_ref": sorted(py8 & ref_names),
            "pick_reading": pick_r,
            "python_prose_top8_overlap": ov_dom,
            "shared_top8_heads": sorted(py8 & pr8),
            "route_reading": share_r,
        }
        print(f"  [AUTOPICK {mtag}] py_top8={res_m['python']['top8_heads']} | pr_top8={res_m['prose']['top8_heads']} | ref_ov={ov_ref}/4 [{pick_r}] | dom_ov={ov_dom}/8 [{share_r}]", flush=True)
        return res_m

    autopick_06 = _run_autopick(m06, "0.6B", set(CHOOSERS_06), bs=8)

    # (D) ~13:35 PT Item 2a (SAME_ITEMS on lk2_fresh), ~11:55 PT Item 3 (BOUNDARY extras on all 26 arms),
    #     ~12:05 PT Item 5 (compute_inc A2->A3 attn companion), and ~13:20 PT Item 1 (POINTER READ, CARRY DOWN, LOOP)
    lk2_ids = [tok.encode(x["prompt"], add_special_tokens=True) for x in lk2_fresh]
    lk2_ans = np.array([int(d10_tids[int(x["ans_val"])]) for x in lk2_fresh], dtype=np.int32)
    lk2_stl = np.array([int(d10_tids[int(x["stale_vals"][0])]) for x in lk2_fresh], dtype=np.int32)

    # Build cells for pointer read, carry-down, loop, and BOUNDARY extras
    cinc_cells = {}
    for fm in ("A", "A2", "A3", "B"):
        its = c2["compute_inc"]["B"] if fm == "B" else c2["compute_inc"]["A"]
        if fm == "A2":
            ps = [cw_mod.to_form_a2(x["prompt"]) for x in its]
        elif fm == "A3":
            ps = [cw_mod.to_form_a3(x["prompt"]) for x in its]
        else:
            ps = [x["prompt"] for x in its]
        ids = [tok.encode(p, add_special_tokens=True) for p in ps]
        pi, po, p1 = [], [], []
        for it, p in zip(its, ps):
            fmk = "A" if fm in ("A", "A2", "A3") else "B"
            isp, osp, o1p = fb_mod.parse_compute_inc_spans(p, fmk, it["comp_str"])
            pi.append(fb_mod.locate_single_char_tok(tok, p, *isp, it["comp_str"]))
            po.append(fb_mod.locate_single_char_tok(tok, p, *osp, "+" if fmk == "A" else "Add"))
            p1.append(fb_mod.locate_single_char_tok(tok, p, *o1p, "1"))
        at = np.array([int(tok.encode(x["ans_str"], add_special_tokens=False)[0]) for x in its], dtype=np.int32)
        cinc_cells[fm] = {"ids": ids, "pi": pi, "po": po, "p1": p1, "ans_t": at}

    scope_cells = {}
    for var in ("V1", "V2"):
        for fm in ("A", "B"):
            its = scope_ds[var][fm]
            ids = [tok.encode(x["prompt"], add_special_tokens=True) for x in its]
            at = np.array([int(tok.encode(x["ans_str"], add_special_tokens=False)[0]) for x in its], dtype=np.int32)
            ct = np.array([int(tok.encode(x["comp_str"], add_special_tokens=False)[0]) for x in its], dtype=np.int32)
            scope_cells[f"{var}_{fm}"] = {"ids": ids, "ans_t": at, "cmp_t": ct}

    mech_cells = {
        "c2_l2_A3": ([tok.encode(cw_mod.to_form_a3(x["prompt"]), add_special_tokens=True) for x in c2["lookup_2assign"]["A"]], np.array([int(d10_tids[int(x["ans_str"])]) for x in c2["lookup_2assign"]["A"]], dtype=np.int32)),
        "c2_l3_A3": ([tok.encode(cw_mod.to_form_a3(x["prompt"]), add_special_tokens=True) for x in c2["lookup_3assign"]["A"]], np.array([int(d10_tids[int(x["ans_str"])]) for x in c2["lookup_3assign"]["A"]], dtype=np.int32)),
        "scr_2a_py_nr": ([tok.encode(x["prompt"], add_special_tokens=True) for x in s2_py_nr], np.array([int(d10_tids[int(x["ans_val"])]) for x in s2_py_nr], dtype=np.int32)),
        "scr_3a_py_nr": ([tok.encode(x["prompt"], add_special_tokens=True) for x in s3_py_nr], np.array([int(d10_tids[int(x["ans_val"])]) for x in s3_py_nr], dtype=np.int32)),
        "scope_V1_py": (scope_cells["V1_A"]["ids"], scope_cells["V1_A"]["ans_t"]),
        "scope_V2_py": (scope_cells["V2_A"]["ids"], scope_cells["V2_A"]["ans_t"]),
        "scope_V1_prose": (scope_cells["V1_B"]["ids"], scope_cells["V1_B"]["ans_t"]),
        "scope_V2_prose": (scope_cells["V2_B"]["ids"], scope_cells["V2_B"]["ans_t"]),
        "c2_cinc_A3": (cinc_cells["A3"]["ids"], cinc_cells["A3"]["ans_t"]),
        "c2_cinc_A2": (cinc_cells["A2"]["ids"], cinc_cells["A2"]["ans_t"]),
        "c2_cinc_B": (cinc_cells["B"]["ids"], cinc_cells["B"]["ans_t"]),
    }
    ptr_eval_cells = ("c2_l2_A3", "c2_l3_A3", "scr_2a_py_nr", "scr_3a_py_nr", "scope_V1_py", "scope_V2_py", "scope_V1_prose", "scope_V2_prose")

    # Verify loop_range=None parity on 16 items!
    lp_ref, _ = bnd_mod.eval_final_fp32_batched(m06, mech_cells["c2_l2_A3"][0][:16], pad_id, all_d10, batch_size=16)
    lp_chk = eval_loop_single_token(m06, mech_cells["c2_l2_A3"][0][:16], pad_id, loop_range=None, batch_size=16)
    assert int((lp_ref == lp_chk).sum()) == 16, f"Loop clean parity failed: {(lp_ref == lp_chk).sum()}/16"
    print("  [LOOP PARITY OK] 16/16 exact match when loop_range=None", flush=True)

    miss_preds: dict[str, np.ndarray] = {}
    bnd_extras: dict[str, Any] = {}
    ptr_read_res: dict[str, Any] = {}
    carry_res: dict[str, Any] = {}
    loop_res: dict[str, Any] = {}

    mech_arms = {
        "untouched", "S2_s101", "S2_s102", "S2_s103",
        "T3a_s101", "T3a_s102", "T3a_s103",
        "T3b_s101", "T3b_s102", "T3b_s103",
        "TASK_s101", "TASK_s102", "TASK_s103",
        "AIM_s101", "CONTROL_4_s101",
    }
    carry_loop_arms = {"untouched", "S2_s101", "T3a_s101", "T3b_s101", "TASK_s101"}

    for arm_name in bnd_mod.GEN_ARMS_ALL_25:
        if arm_name == "untouched":
            m06.load_state_dict(base_sd, strict=True)
        else:
            dfn = [x[3] for x in bnd_mod.ARM_DELTAS if x[0] == arm_name][0]
            rt_mod.apply_saved_delta(m06, base_sd, ckpt_dir / dfn)
        m06.eval()

        # Shared misses on S2 & T3a (3 seeds)
        if arm_name.startswith(("S2_s", "T3a_s")):
            p_lk, _ = bnd_mod.eval_final_fp32_batched(m06, lk2_ids, pad_id, all_d10, batch_size=64)
            miss_preds[arm_name] = p_lk

        # BOUNDARY extras: scope V1/V2 + compute_inc 4-chooser attn on init_x & '1' (ALL 26 arms!)
        sc_arm = {}
        for sk in ("V1_A", "V2_A", "V1_B", "V2_B"):
            ft, _ = bnd_mod.eval_final_fp32_batched(m06, scope_cells[sk]["ids"], pad_id, all_d10, batch_size=64)
            sc_arm[sk] = {
                "said_any": round(float((ft == scope_cells[sk]["ans_t"]).mean()), 5),
                "comp_any": round(float((ft == scope_cells[sk]["cmp_t"]).mean()), 5),
            }
        sc_arm["label_py_A"] = fb_mod.decide_scope_label(sc_arm["V1_A"]["said_any"], sc_arm["V2_A"]["said_any"])
        sc_arm["label_prose_B"] = fb_mod.decide_scope_label(sc_arm["V1_B"]["said_any"], sc_arm["V2_B"]["said_any"])

        ci_arm = {}
        for fm in ("A", "A2", "A3", "B"):
            cc_f = cinc_cells[fm]
            pr_l = capture_selected_heads_full_probs(m06, cc_f["ids"], CHOOSERS_06, pad_id, batch_size=64)
            ci_arm[fm] = {
                f"L{l_}H{h_}": {
                    "init_x": round(float(np.mean([pr_l[i][hi, cc_f["pi"][i]] for i in range(160)])), 5),
                    "inc_op": round(float(np.mean([pr_l[i][hi, cc_f["po"][i]] for i in range(160)])), 5),
                    "inc_one": round(float(np.mean([pr_l[i][hi, cc_f["p1"][i]] for i in range(160)])), 5),
                }
                for hi, (l_, h_) in enumerate(CHOOSERS_06)
            }
        bnd_extras[arm_name] = {"scope_v1_v2": sc_arm, "compute_inc_4head_attn": ci_arm}

        # 1a. POINTER READ
        if arm_name in mech_arms:
            pr_arm = {}
            n_beats = 0
            all_eq = True
            for ck, (c_ids, c_ans) in mech_cells.items():
                ft, _ = bnd_mod.eval_final_fp32_batched(m06, c_ids, pad_id, all_d10, batch_size=64)
                said_acc = float((ft == c_ans).mean())
                pls = capture_selected_heads_full_probs(m06, c_ids, CHOOSERS_06, pad_id, batch_size=64)
                p_accs = {}
                for hi, (l_, h_) in enumerate(CHOOSERS_06):
                    tok_pk = np.array([c_ids[i][int(np.argmax(pls[i][hi]))] for i in range(len(c_ids))], dtype=np.int32)
                    p_accs[f"L{l_}H{h_}"] = round(float((tok_pk == c_ans).mean()), 5)
                pk_l19 = np.array([c_ids[i][int(np.argmax(0.5 * (pls[i][0] + pls[i][1])))] for i in range(len(c_ids))], dtype=np.int32)
                pk_all4 = np.array([c_ids[i][int(np.argmax(pls[i].mean(axis=0)))] for i in range(len(c_ids))], dtype=np.int32)
                p_accs["mean_L19_pair"] = round(float((pk_l19 == c_ans).mean()), 5)
                p_accs["mean_all4"] = round(float((pk_all4 == c_ans).mean()), 5)
                best_ptr = max(p_accs.values())
                pr_arm[ck] = {"said_any": round(said_acc, 5), "pointer": p_accs, "best_minus_said": round(best_ptr - said_acc, 5)}
                if ck in ptr_eval_cells:
                    if best_ptr - said_acc >= 0.10:
                        n_beats += 1
                    if abs(p_accs["mean_all4"] - said_acc) > 0.05:
                        all_eq = False
            lbl_p = "POINTER_BEATS_OUTPUT" if n_beats >= 2 else ("POINTER_EQUALS_AIM" if all_eq else "MIXED")
            ptr_read_res[arm_name] = {"reading": lbl_p, "n_cells_best_ptr_ge_said_plus_010": n_beats, "cells": pr_arm}

        # 1b. CARRY DOWN MIX & 1c. LOOP
        if arm_name in carry_loop_arms:
            cd_arm = {"wt2_nll_16k": {}, "cells": {ck: {} for ck in mech_cells}}
            for a in CARRY_ALPHAS:
                cd_arm["wt2_nll_16k"][str(a)] = eval_wt2_nll_carry_and_loop(m06, tok, wt2_lines, mode="carry", alpha=a)
            for ck, (c_ids, c_ans) in mech_cells.items():
                amap = eval_carry_down_states(m06, c_ids, pad_id, CARRY_ALPHAS, batch_size=64)
                for a in CARRY_ALPHAS:
                    cd_arm["cells"][ck][str(a)] = round(float((amap[a] == c_ans).mean()), 5)
            carry_res[arm_name] = cd_arm

            lp_arm = {}
            for ltag, lrng in (("base", None), ("loop_L19_L21", (19, 21)), ("ctrl_L10_L12", (10, 12))):
                wn = cd_arm["wt2_nll_16k"]["0.0"] if lrng is None else eval_wt2_nll_carry_and_loop(m06, tok, wt2_lines, mode="loop", loop_range=lrng)
                c_sc = {}
                for ck, (c_ids, c_ans) in mech_cells.items():
                    pr_t = eval_loop_single_token(m06, c_ids, pad_id, loop_range=lrng, batch_size=32)
                    c_sc[ck] = round(float((pr_t == c_ans).mean()), 5)
                lp_arm[ltag] = {"wt2_nll_16k": wn, "cells": c_sc}
            loop_res[arm_name] = lp_arm

    del m06, base_sd
    gc.collect()
    torch.cuda.empty_cache()

    # Summarize SAME_ITEMS shared misses on lk2_fresh (S2 & T3a)
    same_items_res: dict[str, Any] = {}
    for grp in ("S2", "T3a"):
        seeds = (101, 102, 103)
        msets = {s: set(int(i) for i in np.where(miss_preds[f"{grp}_s{s}"] != lk2_ans)[0]) for s in seeds}
        all_u = msets[101] | msets[102] | msets[103]
        sh3 = msets[101] & msets[102] & msets[103]
        sh2 = {i for i in all_u if sum(i in msets[s] for s in seeds) == 2}
        sh1 = {i for i in all_u if sum(i in msets[s] for s in seeds) == 1}
        min_sh3_frac = min(len(sh3) / float(len(msets[s])) for s in seeds if len(msets[s]) > 0)
        # Analyze predicted tokens & generator fields on sh3 (and per seed)
        pred_bd = {}
        for s in seeds:
            c_t = Counter()
            for i in msets[s]:
                p = int(miss_preds[f"{grp}_s{s}"][i])
                if p == int(lk2_stl[i]):
                    c_t["first_stale"] += 1
                elif p in d10_set:
                    c_t["other_digit"] += 1
                else:
                    c_t["non_digit"] += 1
            pred_bd[f"s{s}"] = dict(c_t)
        fields_sh3 = {
            "layout": dict(Counter(lk2_fresh[i]["layout"] for i in sh3)),
            "is_recent": dict(Counter(str(lk2_fresh[i]["is_recent"]) for i in sh3)),
            "lag": dict(Counter(int(lk2_fresh[i]["lag"]) for i in sh3)),
            "k_stmts": dict(Counter(int(lk2_fresh[i]["k_stmts"]) for i in sh3)),
            "k_ans": dict(Counter(int(lk2_fresh[i]["k_ans"]) for i in sh3)),
            "ans_val": dict(Counter(int(lk2_fresh[i]["ans_val"]) for i in sh3)),
            "query_ent_top5": Counter(lk2_fresh[i]["query_ent"] for i in sh3).most_common(5),
        }
        same_items_res[grp] = {
            "miss_counts_per_seed": {f"s{s}": len(msets[s]) for s in seeds},
            "union_n": len(all_u),
            "shared_by_3_seeds": len(sh3),
            "shared_by_2_seeds": len(sh2),
            "shared_by_1_seed": len(sh1),
            "min_seed_share_in_all3": round(min_sh3_frac, 5),
            "reading": "SAME_ITEMS" if min_sh3_frac >= 0.80 else "DIFFERENT_ITEMS",
            "pred_type_on_misses": pred_bd,
            "shared3_generator_fields": fields_sh3,
        }

    # Score carry-down & loop locked readings on untouched 0.6B
    cu = carry_res["untouched"]
    base_wt = cu["wt2_nll_16k"]["0.0"]
    base_ci_a3 = cu["cells"]["c2_cinc_A3"]["0.0"]
    base_ci_a2 = cu["cells"]["c2_cinc_A2"]["0.0"]
    rec_cheap_a3 = any((cu["cells"]["c2_cinc_A3"][str(a)] - base_ci_a3 >= 0.10) and (cu["wt2_nll_16k"][str(a)] - base_wt <= 0.02) for a in CARRY_ALPHAS if a > 0)
    rec_any_a3 = any((cu["cells"]["c2_cinc_A3"][str(a)] - base_ci_a3 >= 0.10) for a in CARRY_ALPHAS if a > 0)
    rec_cheap_a2 = any((cu["cells"]["c2_cinc_A2"][str(a)] - base_ci_a2 >= 0.10) and (cu["wt2_nll_16k"][str(a)] - base_wt <= 0.02) for a in CARRY_ALPHAS if a > 0)
    rec_any_a2 = any((cu["cells"]["c2_cinc_A2"][str(a)] - base_ci_a2 >= 0.10) for a in CARRY_ALPHAS if a > 0)
    carry_reading_a3 = "CARRY_DOWN_RECOVERS" if rec_cheap_a3 else ("CARRY_DOWN_COSTLY" if rec_any_a3 else "NO_RECOVERY")
    carry_reading_a2 = "CARRY_DOWN_RECOVERS" if rec_cheap_a2 else ("CARRY_DOWN_COSTLY" if rec_any_a2 else "NO_RECOVERY")

    lu = loop_res["untouched"]
    dwt_lp = lu["loop_L19_L21"]["wt2_nll_16k"] - lu["base"]["wt2_nll_16k"]
    dl3 = max(
        lu["loop_L19_L21"]["cells"]["c2_l3_A3"] - lu["base"]["cells"]["c2_l3_A3"],
        lu["loop_L19_L21"]["cells"]["scr_3a_py_nr"] - lu["base"]["cells"]["scr_3a_py_nr"],
    )
    dci = max(
        lu["loop_L19_L21"]["cells"]["c2_cinc_A3"] - lu["base"]["cells"]["c2_cinc_A3"],
        lu["loop_L19_L21"]["cells"]["c2_cinc_A2"] - lu["base"]["cells"]["c2_cinc_A2"],
    )
    if dwt_lp > 0.25:
        loop_reading = "LOOP_BREAKS"
    elif (dl3 >= 0.10 or dci >= 0.10) and dwt_lp <= 0.05:
        loop_reading = "LOOP_HELPS"
    else:
        loop_reading = "NO_EFFECT"

    # =========================================================================
    # GPU PASS 2: Qwen3-1.7B-Base (HINT THROUGH THE CHOOSERS + AUTOMATIC HEAD PICK)
    # =========================================================================
    print("\n==================== [GPU 2] Qwen3-1.7B-Base ====================", flush=True)
    m17 = AutoModelForCausalLM.from_pretrained(str(snap_17), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to("cuda").eval()
    hint_17 = _run_hint_choosers(m17, CHOOSERS_17, "1.7B")
    autopick_17 = _run_autopick(m17, "1.7B", {(19, 5), (20, 14), (18, 2), (19, 13)}, bs=8)
    del m17
    gc.collect()
    torch.cuda.empty_cache()

    # Print crisp summaries
    print("\n==================== SUMMARY ====================", flush=True)
    print(f"  SAME_ITEMS: S2={same_items_res['S2']['reading']} ({same_items_res['S2']['shared_by_3_seeds']}/{same_items_res['S2']['miss_counts_per_seed']}) | T3a={same_items_res['T3a']['reading']} ({same_items_res['T3a']['shared_by_3_seeds']}/{same_items_res['T3a']['miss_counts_per_seed']})", flush=True)
    print(f"  HINT_0.6B: 2a dL19={d2_l19:+.4f} [{hint_reading_2a}] (S++ dL19={d2_pp:+.4f}) | 3a dL19={d3_l19:+.4f} [{hint_reading_3a}]", flush=True)
    print("  BOUNDARY SCOPE V1/V2 (Py A / Prose B):", flush=True)
    for gn, als in [("untouched", ["untouched"]), ("S2_3s", ["S2_s101","S2_s102","S2_s103"]), ("T3a_3s", ["T3a_s101","T3a_s102","T3a_s103"]), ("T3b_3s", ["T3b_s101","T3b_s102","T3b_s103"]), ("TASK_3s", ["TASK_s101","TASK_s102","TASK_s103"]), ("CTRL_4_3s", ["CONTROL_4_s101","CONTROL_4_s102","CONTROL_4_s103"])]:
        v1a = np.mean([bnd_extras[a]["scope_v1_v2"]["V1_A"]["said_any"] for a in als])
        v2a = np.mean([bnd_extras[a]["scope_v1_v2"]["V2_A"]["said_any"] for a in als])
        v1b = np.mean([bnd_extras[a]["scope_v1_v2"]["V1_B"]["said_any"] for a in als])
        v2b = np.mean([bnd_extras[a]["scope_v1_v2"]["V2_B"]["said_any"] for a in als])
        print(f"    {gn:11s}: Py {v1a:.3f}/{v2a:.3f} [{fb_mod.decide_scope_label(v1a,v2a)}] | Prose {v1b:.3f}/{v2b:.3f} [{fb_mod.decide_scope_label(v1b,v2b)}]", flush=True)
    print("  BOUNDARY c_inc A2 vs A3 4-head attn (init/'1'):", flush=True)
    for a in ("untouched", "S2_s101", "S2_s102", "S2_s103", "T3a_s101", "T3b_s101", "TASK_s101"):
        for fm in ("A2", "A3"):
            d = bnd_extras[a]["compute_inc_4head_attn"][fm]
            s = " ".join(f"{hk}={d[hk]['init_x']:.2f}/{d[hk]['inc_one']:.2f}" for hk in ("L19H4","L19H5","L20H14","L21H8"))
            print(f"    {a:10s} {fm}: {s}", flush=True)
    print(f"  POINTER READ (untouched): [{ptr_read_res['untouched']['reading']}] beats={ptr_read_res['untouched']['n_cells_best_ptr_ge_said_plus_010']}", flush=True)
    for arm in ("untouched", "S2_s101", "T3a_s101", "T3b_s101", "TASK_s101"):
        print(f"    ptr {arm:10s} [{ptr_read_res[arm]['reading']}] l3A3={ptr_read_res[arm]['cells']['c2_l3_A3']['said_any']:.2f}/L19={ptr_read_res[arm]['cells']['c2_l3_A3']['pointer']['mean_L19_pair']:.2f}/all4={ptr_read_res[arm]['cells']['c2_l3_A3']['pointer']['mean_all4']:.2f} | scr2={ptr_read_res[arm]['cells']['scr_2a_py_nr']['said_any']:.2f}/{ptr_read_res[arm]['cells']['scr_2a_py_nr']['pointer']['mean_all4']:.2f} | V1py={ptr_read_res[arm]['cells']['scope_V1_py']['said_any']:.2f}/{ptr_read_res[arm]['cells']['scope_V1_py']['pointer']['mean_all4']:.2f}", flush=True)
    print(f"  CARRY DOWN (untouched): A3=[{carry_reading_a3}] A2=[{carry_reading_a2}] | wt2={cu['wt2_nll_16k']} | cIncA3={cu['cells']['c2_cinc_A3']} | cIncA2={cu['cells']['c2_cinc_A2']}", flush=True)
    print(f"  LOOP (untouched): [{loop_reading}] dWT2={dwt_lp:+.4f} (ctrl={lu['ctrl_L10_L12']['wt2_nll_16k']-lu['base']['wt2_nll_16k']:+.4f}) | l3A3={lu['base']['cells']['c2_l3_A3']:.3f}->{lu['loop_L19_L21']['cells']['c2_l3_A3']:.3f}(ctrl {lu['ctrl_L10_L12']['cells']['c2_l3_A3']:.3f}) | cIncA3={lu['base']['cells']['c2_cinc_A3']:.3f}->{lu['loop_L19_L21']['cells']['c2_cinc_A3']:.3f}(ctrl {lu['ctrl_L10_L12']['cells']['c2_cinc_A3']:.3f})", flush=True)

    rep = {
        "status": "OK",
        "primary_form_note": "A3 (clean ending, no comment) is the primary look-up form from this registration onward.",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__)),
        "parity_audit_400": parity_audit,
        "same_items_lk2_fresh_audit": same_items_res,
        "boundary_forward_extras_26arms": bnd_extras,
        "hint_through_choosers": {
            "prediction": "HINT_USES_CHOOSERS",
            "qwen06b_2a_dL19_S_plus": round(d2_l19, 5),
            "qwen06b_2a_dL19_S_plusplus": round(d2_pp, 5),
            "qwen06b_3a_dL19_S_plus": round(d3_l19, 5),
            "reading_2a": hint_reading_2a,
            "reading_3a": hint_reading_3a,
            "compute_inc_comment_removal_companion_note": "See boundary_forward_extras_26arms compute_inc_4head_attn A2 vs A3 (S2 0.706->0.825 on conf, 0.735->0.825 on c2; TASK 0.169->0.275 on conf, 0.140->0.260 on c2).",
            "qwen06b": hint_06,
            "qwen17b": hint_17,
        },
        "automatic_head_pick": {
            "predictions": ["PICK_MATCHES_SEARCH", "SHARED_HEADS"],
            "layers_screened": AUTO_LAYERS,
            "zero_weight_updates": True,
            "qwen06b": autopick_06,
            "qwen17b": autopick_17,
        },
        "zero_training_mechanism_reads_06b": {
            "pointer_read": {"prediction_untouched": "POINTER_EQUALS_AIM", "by_arm": ptr_read_res},
            "carry_down_mix": {"prediction": "CARRY_DOWN_COSTLY", "reading_cinc_A3": carry_reading_a3, "reading_cinc_A2": carry_reading_a2, "alphas": list(CARRY_ALPHAS), "by_arm": carry_res},
            "loop_L19_L21": {"prediction": "no gain without training", "reading": loop_reading, "dwt2_loop_minus_base": round(dwt_lp, 6), "by_arm": loop_res},
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2))
    print(f"\n[DONE] Wrote {out_p.name} ({out_p.stat().st_size/1024:.1f} KB, sha={sha256_file(out_p)[:12]}) in {rep['elapsed_sec']:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--hf-hub-dir", default="")
    ap.add_argument("--ckpt-dir", default="")
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        for k in ("hf_hub_dir", "ckpt_dir", "data_dir", "out_json"):
            assert getattr(args, k), f"Missing --{k.replace('_', '-')}"
        mode_run(args)


if __name__ == "__main__":
    main()
