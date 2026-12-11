#!/usr/bin/env python3
"""DAMPER AND THE PROSE GAP (Author Note 2026-12-06 ~19:45 PT Item 3).

Forward-only on untouched Qwen3-0.6B-Base, prose_ledger not_recent, screens 2a & 3a:
  a. Zero L22H7 alone, G3={L21H10,L22H7,L22H8}, and two matched controls (all_pos & t_read),
     reporting both clean L22H9-free controls (seed=20261296) and dd30b68 controls (seed=20261295,
     CTRL_G3_a includes L22H9 flagged): said_newest / said_first / said_other (+ said_mid on 3a).
  b. With real AFTER_L21 push (a in {1.0, 2.0}, in-split & cross-split) and the 5 norm-matched
     random pushes (20261286..20261290): G3, L22H7, L22H8, L21H10 DLA on newest (c10 & raw),
     and L22H7/L22H8/L21H10 attention to newest & first value tokens.
  c. Exhaustive reading incl. WORSE (~19:45 PT Item 1e & 3c). Prediction: DAMPER_EXPLAINS_PART.

Single-token accuracy uses fp32 read-out (matches fp64 on 400/400 items; bf16 matches 379).
Zero prompt or response text stored.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR_DEFAULT = SCRIPT_DIR.parent / "v4_reasoning_unlock"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_5model_forward_bundle_cuda as fb_mod  # noqa: E402
import run_exploratory_boundary_cuda as bnd_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402

REV_Q06 = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
RAND_SEEDS = (20261286, 20261287, 20261288, 20261289, 20261290)
CTRL_CLEAN_SEED = 20261296
ALPHAS = (1.0, 2.0)

G3_HEADS: tuple[tuple[int, int], ...] = ((21, 10), (22, 7), (22, 8))
L22H7_ONLY: tuple[tuple[int, int], ...] = ((22, 7),)
DD30_CTRL_A: tuple[tuple[int, int], ...] = ((21, 9), (22, 9), (22, 13))  # includes L22H9!
DD30_CTRL_B: tuple[tuple[int, int], ...] = ((21, 6), (22, 2), (22, 12))
FORBID_CLEAN = set(G3_HEADS) | {(19, 4), (19, 5), (20, 14), (21, 8), (22, 9), (22, 6)}

HEAD_DIM = 128
GQA_GROUP = 2
N_HEADS_Q = 16


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def build_clean_controls() -> dict[str, tuple[tuple[int, int], ...]]:
    rng = random.Random(CTRL_CLEAN_SEED)
    a21 = [h for h in range(N_HEADS_Q) if (21, h) not in FORBID_CLEAN]
    a22 = [h for h in range(N_HEADS_Q) if (22, h) not in FORBID_CLEAN]
    p21 = rng.sample(a21, 2)
    p22 = rng.sample(a22, 4)
    p22_1 = rng.sample([h for h in a22 if h not in p22], 2)
    ca = tuple(sorted([(21, p21[0]), (22, p22[0]), (22, p22[1])]))
    cb = tuple(sorted([(21, p21[1]), (22, p22[2]), (22, p22[3])]))
    return {
        "CLEAN_CTRL_G3_a": ca,
        "CLEAN_CTRL_G3_b": cb,
        "CLEAN_CTRL_1h_a": ((22, p22_1[0]),),
        "CLEAN_CTRL_1h_b": ((22, p22_1[1]),),
    }


def decide_damper_verdict(
    base_oth: float,
    g3_oth: float,
    ca_oth: float,
    cb_oth: float,
    base_g3_c10_new: float,
    real_g3_c10_new: float,
    rand_rows: list[tuple[float, float]],  # (d_acc, g3_c10_new)
    no_lift_thresh: float = 0.05,
) -> dict[str, Any]:
    red_g3 = base_oth - g3_oth
    red_ca = base_oth - ca_oth
    red_cb = base_oth - cb_oth
    frac_cut = (red_g3 / base_oth) if base_oth > 0 else 0.0
    # Shrinkage of negative push (-c10_new)
    b_mag = -base_g3_c10_new
    real_shrink = ((b_mag - (-real_g3_c10_new)) / b_mag) if b_mag > 1e-6 else 0.0
    nl_shrinks = [((b_mag - (-c10)) / b_mag) if b_mag > 1e-6 else 0.0 for da, c10 in rand_rows if da <= no_lift_thresh]
    push_through = bool(real_shrink >= 0.50 and len(nl_shrinks) > 0 and all(s < 0.25 for s in nl_shrinks))

    if red_g3 < 0.0:
        lbl = "WORSE"
    elif frac_cut >= (1.0 / 3.0) and red_g3 > max(red_ca, red_cb):
        lbl = "PUSH_WORKS_THROUGH_THE_DAMPER" if push_through else "DAMPER_EXPLAINS_PART"
    elif abs(red_g3) < min(abs(red_ca), abs(red_cb)):
        lbl = "NOT_THE_DAMPER"
    else:
        lbl = "MIXED"
    return {
        "label": lbl,
        "prediction": "DAMPER_EXPLAINS_PART",
        "base_said_other": round(base_oth, 5),
        "zero_G3_said_other": round(g3_oth, 5),
        "red_G3": round(red_g3, 5),
        "frac_cut_G3": round(frac_cut, 5),
        "red_ctrl_a": round(red_ca, 5),
        "red_ctrl_b": round(red_cb, 5),
        "base_G3_c10_new": round(base_g3_c10_new, 5),
        "real_push_G3_c10_new": round(real_g3_c10_new, 5),
        "real_push_shrink_frac": round(real_shrink, 5),
        "n_rand_no_lift": len(nl_shrinks),
        "rand_no_lift_shrink_fracs": [round(x, 5) for x in nl_shrinks],
        "push_through_clause": push_through,
    }


def eval_pass(
    model: Any,
    sd: dict[str, Any],
    d10_tids: np.ndarray,
    pad_id: int,
    zero_heads: tuple[tuple[int, int], ...] | None = None,
    all_pos: bool = True,
    add_after_l21: Any | None = None,
    capture_dla_attn: bool = False,
    batch_size: int = 32,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    device = next(model.parameters()).device
    ids_l = sd["ids"]; N = len(ids_l)
    ans_t = sd["ans_tid"]; fst_t = sd["fst_tid"]; mid_t = sd["mid_tid"]
    ans_di = sd["ans_didx"]; fst_di = sd["fst_didx"]
    pn_l = sd["pos_new"]; pf_l = sd["pos_fst"]
    W_lm = model.lm_head.weight.detach().float()
    d10_tc = torch.tensor(d10_tids.tolist(), dtype=torch.long, device=device)
    W_d10 = W_lm.index_select(0, d10_tc)
    d10_set = set(int(x) for x in d10_tids.tolist())
    norm_w = model.model.norm.weight.detach().float()
    norm_eps = float(model.model.norm.variance_epsilon)

    top1_any = np.empty(N, dtype=np.int32)
    dla_d10 = {f"L{l}H{h}": np.empty((N, 10), dtype=np.float32) for l, h in G3_HEADS} if capture_dla_attn else None
    att_new = {f"L{l}H{h}": 0.0 for l, h in G3_HEADS}
    att_fst = {f"L{l}H{h}": 0.0 for l, h in G3_HEADS}
    wo_sl = {(l, h): model.model.layers[l].self_attn.o_proj.weight[:, h * HEAD_DIM : (h + 1) * HEAD_DIM].detach().float() for l, h in G3_HEADS}

    ctx: dict[str, Any] = {}
    hooks = []
    saved_fwds = []
    max_norm_err = 0.0
    try:
        if zero_heads:
            zb: dict[int, list[int]] = {}
            for l, h in zero_heads:
                zb.setdefault(l, []).append(h)
            for l, hs in zb.items():
                op = model.model.layers[l].self_attn.o_proj
                def _mk_z(hlist: list[int]):
                    def _pre(_m, inp):
                        x = inp[0].clone()
                        if all_pos:
                            for hh in hlist:
                                x[:, :, hh * HEAD_DIM : (hh + 1) * HEAD_DIM] = 0
                        else:
                            tr = ctx["tr"]; bi = torch.arange(tr.size(0), device=x.device)
                            for hh in hlist:
                                x[bi, tr, hh * HEAD_DIM : (hh + 1) * HEAD_DIM] = 0
                        return (x,) + inp[1:]
                    return _pre
                hooks.append(op.register_forward_pre_hook(_mk_z(hs)))

        if add_after_l21 is not None:
            dv = add_after_l21
            def _hk21(_m, _inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                hs = hs.clone()
                tr = ctx["tr"]; bi = torch.arange(tr.size(0), device=hs.device)
                hs[bi, tr, :] = (hs[bi, tr, :].float() + dv).to(hs.dtype)
                return (hs,) + out[1:] if isinstance(out, tuple) else hs
            hooks.append(model.model.layers[21].register_forward_hook(_hk21))

        if capture_dla_attn:
            by_l: dict[int, list[int]] = {}
            for l, h in G3_HEADS:
                by_l.setdefault(l, []).append(h)
            for l, hs in by_l.items():
                op = model.model.layers[l].self_attn.o_proj
                def _mk_raw(li: int, hlist: list[int]):
                    def _pre(_m, inp):
                        x = inp[0]; tr = ctx["tr"]; bi = torch.arange(tr.size(0), device=x.device)
                        xt = x[bi, tr, :].float()
                        for hh in hlist:
                            ctx["raw"][(li, hh)] = xt[:, hh * HEAD_DIM : (hh + 1) * HEAD_DIM] @ wo_sl[(li, hh)].T
                    return _pre
                hooks.append(op.register_forward_pre_hook(_mk_raw(l, hs)))

                attn = model.model.layers[l].self_attn
                of = attn.forward
                saved_fwds.append((attn, of))
                def _mk_af(li: int, hlist: list[int], orig_f: Any):
                    def _af(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kw):
                        inp_sh = hidden_states.shape[:-1]; hid_sh = (*inp_sh, -1, self.head_dim)
                        q_st = self.q_norm(self.q_proj(hidden_states).view(hid_sh)).transpose(1, 2)
                        k_st = self.k_norm(self.k_proj(hidden_states).view(hid_sh)).transpose(1, 2)
                        cos, sin = position_embeddings
                        q_st, k_st = apply_rotary_pos_emb(q_st, k_st, cos, sin)
                        tr, a2 = ctx["tr"], ctx["a2"]; bi = torch.arange(tr.size(0), device=q_st.device)
                        vk = (a2 == 1) & (torch.arange(k_st.size(2), device=q_st.device).unsqueeze(0) <= tr.unsqueeze(1))
                        for hh in hlist:
                            gg = hh // GQA_GROUP
                            sc = torch.bmm(q_st[bi, hh, tr, :].float().unsqueeze(1), k_st[:, gg, :, :].float().transpose(1, 2)).squeeze(1) * float(self.scaling)
                            p = F.softmax(sc.masked_fill(~vk, -1e9), dim=-1)
                            att_new[f"L{li}H{hh}"] += float(p[bi, ctx["pn"]].sum().item())
                            att_fst[f"L{li}H{hh}"] += float(p[bi, ctx["pf"]].sum().item())
                        return orig_f(hidden_states, position_embeddings, attention_mask, past_key_values, **kw)
                    return _af
                attn.forward = types.MethodType(_mk_af(l, hs, of), attn)

            def _pre_n(_m, inp):
                x = inp[0]; tr = ctx["tr"]
                ctx["h_pre"] = x[torch.arange(tr.size(0), device=x.device), tr, :].float()
            hooks.append(model.model.norm.register_forward_pre_hook(_pre_n))

        with torch.inference_mode():
            for s0 in range(0, N, batch_size):
                e0 = min(N, s0 + batch_size); sub = ids_l[s0:e0]; bs = len(sub)
                ml = max(len(x) for x in sub)
                inp = torch.full((bs, ml), pad_id, dtype=torch.long, device=device)
                am = torch.zeros((bs, ml), dtype=torch.long, device=device)
                for j, x in enumerate(sub):
                    inp[j, : len(x)] = torch.tensor(x, dtype=torch.long, device=device); am[j, : len(x)] = 1
                tr = torch.tensor([len(x) - 1 for x in sub], dtype=torch.long, device=device)
                ctx["tr"] = tr; ctx["a2"] = am; ctx["raw"] = {}
                ctx["pn"] = torch.tensor(pn_l[s0:e0], dtype=torch.long, device=device)
                ctx["pf"] = torch.tensor(pf_l[s0:e0], dtype=torch.long, device=device)
                hp = model.model(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state[torch.arange(bs, device=device), tr].float()
                top1_any[s0:e0] = (hp @ W_lm.T).argmax(dim=-1).cpu().numpy()
                if capture_dla_attn and dla_d10 is not None:
                    hpre = ctx["h_pre"]
                    inv_r = torch.rsqrt(hpre.pow(2).mean(dim=-1, keepdim=True) + norm_eps)
                    h_b16 = (model.model.norm.weight * (hpre * inv_r).to(torch.bfloat16)).float()
                    assert float((h_b16 - hp).abs().max().item()) < 1e-4
                    scale = inv_r * norm_w.unsqueeze(0)
                    max_norm_err = max(max_norm_err, float((hpre * scale - hp).abs().max().item()))
                    for l, h in G3_HEADS:
                        dla_d10[f"L{l}H{h}"][s0:e0] = ((ctx["raw"][(l, h)] * scale) @ W_d10.T).cpu().numpy()
    finally:
        for hk in hooks:
            hk.remove()
        for attn, of in saved_fwds:
            attn.forward = of

    sn = float((top1_any == ans_t).mean())
    sf = float((top1_any == fst_t).mean())
    nd = float(np.mean([int(x) not in d10_set for x in top1_any]))
    out: dict[str, Any] = {
        "said_newest": round(sn, 5),
        "said_first": round(sf, 5),
        "said_other": round(max(0.0, 1.0 - sn - sf - nd), 5),
        "non_digit": round(nd, 5),
    }
    if mid_t is not None:
        sm = float((top1_any == mid_t).mean())
        out["said_mid"] = round(sm, 5)
        out["said_other_excl_mid"] = round(max(0.0, 1.0 - sn - sf - sm - nd), 5)
    if capture_dla_attn and dla_d10 is not None:
        assert max_norm_err < 0.5
        ii = np.arange(N)
        dla_sum = {}
        mats = {"G3": sum(dla_d10[f"L{l}H{h}"] for l, h in G3_HEADS), **dla_d10}
        for k, m in mats.items():
            mu = m.mean(axis=1)
            vr = m[ii, ans_di]; vw = m[ii, fst_di]
            dla_sum[k] = {
                "raw_newest": round(float(vr.mean()), 5),
                "raw_first": round(float(vw.mean()), 5),
                "margin": round(float((vr - vw).mean()), 5),
                "c10_newest": round(float((vr - mu).mean()), 5),
                "c10_first": round(float((vw - mu).mean()), 5),
            }
        out["dla"] = dla_sum
        out["attn"] = {f"L{l}H{h}": {"newest": round(att_new[f"L{l}H{h}"] / N, 5), "first": round(att_fst[f"L{l}H{h}"] / N, 5)} for l, h in G3_HEADS}
    return out


def mode_self_test() -> None:
    t0 = time.time()
    cc = build_clean_controls()
    assert len(cc["CLEAN_CTRL_G3_a"]) == 3 and len(cc["CLEAN_CTRL_G3_b"]) == 3
    assert (22, 9) not in cc["CLEAN_CTRL_G3_a"] and (22, 9) not in cc["CLEAN_CTRL_G3_b"]
    assert decide_damper_verdict(0.30, 0.35, 0.30, 0.30, -0.7, -0.2, [(0.0, -0.65)])["label"] == "WORSE"
    assert decide_damper_verdict(0.30, 0.15, 0.28, 0.29, -0.7, -0.2, [(0.0, -0.65)])["label"] == "PUSH_WORKS_THROUGH_THE_DAMPER"
    assert decide_damper_verdict(0.30, 0.15, 0.28, 0.29, -0.7, -0.6, [(0.0, -0.65)])["label"] == "DAMPER_EXPLAINS_PART"
    assert decide_damper_verdict(0.30, 0.29, 0.25, 0.26, -0.7, -0.6, [(0.0, -0.65)])["label"] == "NOT_THE_DAMPER"
    assert decide_damper_verdict(0.30, 0.25, 0.29, 0.29, -0.7, -0.6, [(0.0, -0.65)])["label"] == "MIXED"
    print(json.dumps({"status": "SELF_TEST_PASS", "script_sha256": sha256_file(Path(__file__)), "clean_controls": {k: [f"L{l}H{h}" for l, h in v] for k, v in cc.items()}, "elapsed_sec": round(time.time() - t0, 3)}))


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()
    device = torch.device("cuda:0")

    home = Path.home()
    snap = (Path(args.hf_hub_dir) if args.hf_hub_dir else home / ".cache/huggingface/hub") / f"models--Qwen--Qwen3-0.6B-Base/snapshots/{REV_Q06}"
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    d10_tids = np.array([int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)], dtype=np.int32)
    tid_to_di = {int(t): i for i, t in enumerate(d10_tids)}

    s2_all = gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=160)
    s3_all = gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=160)

    def _prep(its: list[dict[str, Any]], is3: bool) -> dict[str, Any]:
        ids = [tok.encode(x["prompt"], add_special_tokens=True) for x in its]
        ans = np.array([int(d10_tids[int(x["ans_val"])]) for x in its], dtype=np.int32)
        fv = [int(x["val_first"] if is3 else x["stale_vals"][0]) for x in its]
        fst = np.array([int(d10_tids[v]) for v in fv], dtype=np.int32)
        mid = np.array([int(d10_tids[int(x["val_mid"])]) for x in its], dtype=np.int32) if is3 else None
        pn, pf = [], []
        for x in its:
            p = x["prompt"]
            sn = x["spans"][int(x["k_ans"])]
            pn.append(fb_mod.locate_single_char_tok(tok, p, int(sn["val_s"]), int(sn["val_e"]), str(x["ans_val"])))
            s0 = x["spans"][min(int(k) for k in x["stale_stmt_idxs"]) if is3 else int(x["stale_stmt_idxs"][0])]
            pf.append(fb_mod.locate_single_char_tok(tok, p, int(s0["val_s"]), int(s0["val_e"]), str(x["val_first"] if is3 else x["stale_vals"][0])))
        return {"ids": ids, "ans_tid": ans, "fst_tid": fst, "mid_tid": mid, "ans_didx": np.array([tid_to_di[int(t)] for t in ans]), "fst_didx": np.array([tid_to_di[int(t)] for t in fst]), "pos_new": pn, "pos_fst": pf}

    splits = {}
    for sk, raw, is3 in (("2a", s2_all, False), ("3a", s3_all, True)):
        splits[sk] = {
            "py": _prep([x for x in raw if x["layout"] == "python_assign" and not x["is_recent"]], is3),
            "pr": _prep([x for x in raw if x["layout"] == "prose_ledger" and not x["is_recent"]], is3),
        }

    model = AutoModelForCausalLM.from_pretrained(str(snap), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to(device)
    model.eval()

    # Startup logit parity assert
    chk = splits["2a"]["pr"]["ids"][:8]; ml = max(len(x) for x in chk)
    ic = torch.full((8, ml), pad_id, dtype=torch.long, device=device)
    ac = torch.zeros((8, ml), dtype=torch.long, device=device)
    for j, x in enumerate(chk):
        ic[j, : len(x)] = torch.tensor(x, dtype=torch.long, device=device); ac[j, : len(x)] = 1
    with torch.inference_mode():
        rl = model(input_ids=ic, attention_mask=ac, use_cache=False).logits
        lc = torch.tensor([len(x) - 1 for x in chk], dtype=torch.long, device=device)
        rd10 = rl[torch.arange(8, device=device), lc].index_select(1, torch.tensor(d10_tids.tolist(), device=device)).float().cpu().numpy()
    _, c10 = bnd_mod.eval_final_fp32_batched(model, chk, pad_id, d10_tids.tolist(), batch_size=8)
    par_diff = float(np.max(np.abs(c10 - rd10)))
    assert par_diff < 0.25
    print(f"[STARTUP PARITY OK] max|diff|={par_diff:.5f}", flush=True)

    # Capture post-L21 residual mean diff (prose - python) matching 1fd980b2 & a40352c
    def _cap_l21(id_lists: list[list[int]]) -> np.ndarray:
        out = np.empty((len(id_lists), int(model.config.hidden_size)), dtype=np.float32)
        c_ = {}
        def _hk(_m, _i, o):
            hs = o[0] if isinstance(o, tuple) else o
            tr = c_["tr"]; c_["v"] = hs[torch.arange(tr.size(0), device=hs.device), tr, :].float().cpu().numpy()
        hk = model.model.layers[21].register_forward_hook(_hk)
        try:
            with torch.inference_mode():
                for s0 in range(0, len(id_lists), 32):
                    sub = id_lists[s0:s0+32]; ml_ = max(len(x) for x in sub)
                    ip = torch.full((len(sub), ml_), pad_id, dtype=torch.long, device=device)
                    am = torch.zeros((len(sub), ml_), dtype=torch.long, device=device)
                    for j, x in enumerate(sub):
                        ip[j, :len(x)] = torch.tensor(x, dtype=torch.long, device=device); am[j, :len(x)] = 1
                    c_["tr"] = torch.tensor([len(x)-1 for x in sub], dtype=torch.long, device=device)
                    _ = model.model(input_ids=ip, attention_mask=am, use_cache=False)
                    out[s0:s0+len(sub)] = c_["v"]
        finally:
            hk.remove()
        return out

    diff21 = {sk: (_cap_l21(splits[sk]["pr"]["ids"]).mean(0) - _cap_l21(splits[sk]["py"]["ids"]).mean(0)).astype(np.float32) for sk in ("2a", "3a")}
    cc = build_clean_controls()
    z_groups = {
        "L22H7": L22H7_ONLY,
        "G3": G3_HEADS,
        "CLEAN_CTRL_G3_a": cc["CLEAN_CTRL_G3_a"],
        "CLEAN_CTRL_G3_b": cc["CLEAN_CTRL_G3_b"],
        "CLEAN_CTRL_1h_a": cc["CLEAN_CTRL_1h_a"],
        "CLEAN_CTRL_1h_b": cc["CLEAN_CTRL_1h_b"],
        "DD30_CTRL_G3_a_incl_L22H9": DD30_CTRL_A,
        "DD30_CTRL_G3_b": DD30_CTRL_B,
    }

    part_a: dict[str, Any] = {}
    part_b: dict[str, Any] = {}
    bases: dict[str, Any] = {}
    for sk in ("2a", "3a"):
        osk = "3a" if sk == "2a" else "2a"
        pr_sd = splits[sk]["pr"]
        b_row = eval_pass(model, pr_sd, d10_tids, pad_id, capture_dla_attn=True)
        bases[sk] = b_row
        print(f"  [BASE {sk}] sn={b_row['said_newest']:.3f} sf={b_row['said_first']:.3f} oth={b_row['said_other']:.3f} | G3_c10={b_row['dla']['G3']['c10_newest']:+.3f} L22H7_c10={b_row['dla']['L22H7']['c10_newest']:+.3f} L22H7_att={b_row['attn']['L22H7']['newest']:.3f}", flush=True)

        pa_sk: dict[str, Any] = {}
        for zm, ap_f in (("all_pos", True), ("t_read", False)):
            pa_sk[zm] = {gn: eval_pass(model, pr_sd, d10_tids, pad_id, zero_heads=hs, all_pos=ap_f) for gn, hs in z_groups.items()}
        part_a[sk] = pa_sk
        print(f"  [PART A {sk} AP] G3 oth={pa_sk['all_pos']['G3']['said_other']:.3f}(sn={pa_sk['all_pos']['G3']['said_newest']:.3f}) L22H7 oth={pa_sk['all_pos']['L22H7']['said_other']:.3f} cleanC={pa_sk['all_pos']['CLEAN_CTRL_G3_a']['said_other']:.3f}/{pa_sk['all_pos']['CLEAN_CTRL_G3_b']['said_other']:.3f}", flush=True)

        pb_sk: dict[str, Any] = {}
        for a in ALPHAS:
            ri = eval_pass(model, pr_sd, d10_tids, pad_id, add_after_l21=torch.tensor(-a * diff21[sk], device=device), capture_dla_attn=True)
            rc = eval_pass(model, pr_sd, d10_tids, pad_id, add_after_l21=torch.tensor(-a * diff21[osk], device=device), capture_dla_attn=True)
            rds = []
            for rs in RAND_SEEDS:
                rg = np.random.default_rng(rs + int(a * 100) + 21)
                u = rg.normal(size=diff21[sk].shape).astype(np.float32)
                u = u / float(np.linalg.norm(u)) * float(np.linalg.norm(diff21[sk]))
                rr = eval_pass(model, pr_sd, d10_tids, pad_id, add_after_l21=torch.tensor(-a * u, device=device), capture_dla_attn=True)
                rr["seed"] = rs; rds.append(rr)
            pb_sk[f"a{a:.1f}"] = {"real_in": ri, "real_cross": rc, "rand_5": rds}
            print(f"  [PART B {sk} a={a:.1f}] real sn={ri['said_newest']:.3f} oth={ri['said_other']:.3f} G3_c10={ri['dla']['G3']['c10_newest']:+.3f} L22H7_c10={ri['dla']['L22H7']['c10_newest']:+.3f} L22H7_att={ri['attn']['L22H7']['newest']:.3f}", flush=True)
        part_b[sk] = pb_sk

    del model
    gc.collect()
    torch.cuda.empty_cache()

    verdicts: dict[str, Any] = {}
    b2 = bases["2a"]
    for cset, ka, kb in (("clean_no_L22H9", "CLEAN_CTRL_G3_a", "CLEAN_CTRL_G3_b"), ("dd30b68_incl_L22H9", "DD30_CTRL_G3_a_incl_L22H9", "DD30_CTRL_G3_b")):
        for zm in ("all_pos", "t_read"):
            for ak in ("a1.0", "a2.0"):
                rds = [(x["said_newest"] - b2["said_newest"], x["dla"]["G3"]["c10_newest"]) for x in part_b["2a"][ak]["rand_5"]]
                verdicts[f"{cset}|{zm}|{ak}"] = decide_damper_verdict(
                    b2["said_other"], part_a["2a"][zm]["G3"]["said_other"],
                    part_a["2a"][zm][ka]["said_other"], part_a["2a"][zm][kb]["said_other"],
                    b2["dla"]["G3"]["c10_newest"], part_b["2a"][ak]["real_in"]["dla"]["G3"]["c10_newest"], rds,
                )

    out_p = Path(args.out_json)
    rep = {
        "status": "OK",
        "experiment": "DAMPER_AND_THE_PROSE_GAP",
        "authority_ref": "Author Note 2026-12-06 ~19:45 PT Item 3 (and Item 1e WORSE label)",
        "fp32_readout_note": "Single-token accuracy uses the fp32 read-out, which matches fp64 on 400 of 400 items; the bf16 read-out matches on 379 (bs=32).",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__)),
        "startup_logit_parity_max_abs_diff": round(par_diff, 6),
        "diff21_l2_norms": {sk: round(float(np.linalg.norm(diff21[sk])), 4) for sk in ("2a", "3a")},
        "groups": {k: [f"L{l}H{h}" for l, h in v] for k, v in z_groups.items()},
        "ctrl_clean_rng_seed": CTRL_CLEAN_SEED,
        "rand_push_seeds": list(RAND_SEEDS),
        "dd30_ctrl_a_flag": "DD30_CTRL_G3_a includes L22H9 (AUTO HEAD PICK head from 7ccc5c5).",
        "verdicts_2a": verdicts,
        "baselines": bases,
        "part_a_zeroing": part_a,
        "part_b_after_L21_push_dla_and_attn": part_b,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2) + "\n")
    print(f"\n=== VERDICTS (2a) ===", flush=True)
    for k, v in verdicts.items():
        print(f"  {k:34s}: {v['label']} (cut={v['frac_cut_G3']:.3f}, shrink={v['real_push_shrink_frac']:.3f})", flush=True)
    print(f"[DONE] Wrote {out_p.name} ({out_p.stat().st_size/1024:.1f} KB, sha={sha256_file(out_p)}) in {rep['elapsed_sec']:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument("--hf-hub-dir", default="")
    ap.add_argument("--out-json", default=str(OUT_DIR_DEFAULT / "exploratory_damper_prose_gap_report.json"))
    args = ap.parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
