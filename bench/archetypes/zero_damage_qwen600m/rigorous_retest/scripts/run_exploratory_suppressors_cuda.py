#!/usr/bin/env python3
"""WHAT DO THE SUPPRESSORS PUSH DOWN (forward-only, untouched / S2 / S2g x 3 seeds).

Authority:
  - Author Note 2026-12-06 ~16:40 PT (design & prediction)
  - Author Note 2026-12-06 ~17:00 PT Item 1 (G3-only verdict, G1 raw-write parity check,
    G1 indirect read)
  - Author Note 2026-12-06 ~17:05 PT Item 2 (apply Item 1 before pre-reg commit)

Suppressor groups & provenance (exp256/zero-damage-shape-transfer):
  - 5be00dc: HEAD FUNCTION MAP (exploratory_qwen06b_head_function_map_report.json,
    SHA 87b97af4d2b0...), classifying a2_ko_suppressors_all400 (8 heads) from the fixed
    22-head selector pool (a9a921f).
  - b882d65: 3a. SPLIT THE EIGHT (exploratory_qwen06b_addon_3a_split_eight_report.json,
    SHA ac8aa6955006...), splitting into:
      * G1 (L17-L18, 4h): L17H1, L17H2, L18H1, L18H2  (nr200 subset: L17H1, L18H1)
      * G2 (L19, 1h):     L19H4  (trained chooser head in S2/S2g; reference DLA only)
      * G3 (L21-L22, 3h): L21H10, L22H7, L22H8        (identical in all400 & nr200)

Single-token accuracy uses the fp32 read-out (matches fp64 on 400/400 items; bf16 matches 379).
Zero prompt or response text stored.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import sys
import time
import types
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR_DEFAULT = SCRIPT_DIR.parent / "v4_reasoning_unlock"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_clean_wording_and_hint_cuda as cw_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402
import run_exploratory_selective_repair_part1_cuda as p1_mod  # noqa: E402

REV_Q06 = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
SEEDS_3 = (101, 102, 103)
CTRL_RNG_SEED = 20261295  # fresh unused seed >= 20261295

G1_HEADS: tuple[tuple[int, int], ...] = ((17, 1), (17, 2), (18, 1), (18, 2))
G1_NR200: tuple[tuple[int, int], ...] = ((17, 1), (18, 1))
G2_REF: tuple[tuple[int, int], ...] = ((19, 4),)
G3_HEADS: tuple[tuple[int, int], ...] = ((21, 10), (22, 7), (22, 8))
CHOOSER_4: tuple[tuple[int, int], ...] = ((19, 4), (19, 5), (20, 14), (21, 8))
TRACK_ATTN: tuple[tuple[int, int], ...] = ((19, 4), (19, 5), (20, 14))

N_HEADS_Q = 16
HEAD_DIM = 128
GQA_GROUP = 2
D_MODEL = 1024


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def fmt_heads(hs: tuple[tuple[int, int], ...]) -> list[str]:
    return [f"L{l}H{h}" for l, h in hs]


def sample_two_disjoint_controls(
    target: tuple[tuple[int, int], ...],
    forbidden: set[tuple[int, int]],
    rng: random.Random,
) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
    by_l = Counter(l for l, _ in target)
    a_list: list[tuple[int, int]] = []
    b_list: list[tuple[int, int]] = []
    for l in sorted(by_l):
        k = by_l[l]
        avail = [h for h in range(N_HEADS_Q) if (l, h) not in forbidden]
        assert len(avail) >= 2 * k, f"Not enough free heads at L{l}: {len(avail)} < {2*k}"
        pick = rng.sample(avail, 2 * k)
        a_list.extend((l, h) for h in sorted(pick[:k]))
        b_list.extend((l, h) for h in sorted(pick[k:]))
    ta, tb = tuple(a_list), tuple(b_list)
    assert set(ta).isdisjoint(set(tb))
    assert set(ta).isdisjoint(forbidden) and set(tb).isdisjoint(forbidden)
    assert Counter(l for l, _ in ta) == by_l and Counter(l for l, _ in tb) == by_l
    return ta, tb


def build_control_groups() -> dict[str, tuple[tuple[int, int], ...]]:
    rng = random.Random(CTRL_RNG_SEED)
    forb = set(G1_HEADS) | set(G3_HEADS) | set(CHOOSER_4)
    g1_a, g1_b = sample_two_disjoint_controls(G1_HEADS, forb, rng)
    g3_a, g3_b = sample_two_disjoint_controls(G3_HEADS, forb, rng)
    return {
        "CTRL_G1_a": g1_a,
        "CTRL_G1_b": g1_b,
        "CTRL_G3_a": g3_a,
        "CTRL_G3_b": g3_b,
        "CTRL_G1G3_a": tuple(sorted(g1_a + g3_a)),
        "CTRL_G1G3_b": tuple(sorted(g1_b + g3_b)),
    }


def locate_span_tok(tok: Any, prompt: str, s_ch: int, e_ch: int, add_special: bool = True) -> int:
    enc = tok(prompt, add_special_tokens=add_special, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    hits = [i for i, (a, b) in enumerate(offs) if b > a and a <= s_ch and b >= e_ch]
    if hits:
        return int(hits[-1])
    hits2 = [i for i, (a, b) in enumerate(offs) if b > a and max(a, s_ch) < min(b, e_ch)]
    assert hits2, f"Span ({s_ch},{e_ch}) not mapped in prompt len={len(prompt)}"
    return int(hits2[-1])


def decide_g3_verdict(
    unt_m: float,
    s2_m: float,
    s2g_m: float,
    s2g_da_g3: float,
    s2g_da_ca: float,
    s2g_da_cb: float,
) -> dict[str, Any]:
    beats_ctrls = bool(s2g_da_g3 < 0.0 and s2g_da_g3 < min(s2g_da_ca, s2g_da_cb))
    if unt_m < 0.0 and s2_m > 0.0 and s2g_m > 0.0 and beats_ctrls:
        label = "SUPPRESSION_FOLLOWS_THE_CHOICE"
    elif s2_m < 0.0 and s2g_m < 0.0:
        label = "SUPPRESSORS_HAVE_THEIR_OWN_AIM"
    else:
        label = "MIXED"
    return {
        "label": label,
        "prediction": "SUPPRESSION_FOLLOWS_THE_CHOICE",
        "unt_G3_margin": round(unt_m, 5),
        "S2_G3_margin": round(s2_m, 5),
        "S2g_G3_margin": round(s2g_m, 5),
        "S2g_dacc_zero_G3": round(s2g_da_g3, 5),
        "S2g_dacc_zero_ctrl_a": round(s2g_da_ca, 5),
        "S2g_dacc_zero_ctrl_b": round(s2g_da_cb, 5),
        "zero_G3_lowers_more_than_both_ctrls": beats_ctrls,
    }


def decide_g1_indirect_verdict(
    s2g_da_g1: float,
    s2g_da_ca: float,
    s2g_da_cb: float,
) -> dict[str, Any]:
    beyond_a = abs(s2g_da_g1 - s2g_da_ca)
    beyond_b = abs(s2g_da_g1 - s2g_da_cb)
    mag_excess = abs(s2g_da_g1) - max(abs(s2g_da_ca), abs(s2g_da_cb))
    trig_diff = bool(beyond_a >= 0.05 and beyond_b >= 0.05)
    trig_mag = bool(mag_excess >= 0.05)
    label = "G1_STILL_FEEDS_THE_CHOOSERS" if trig_diff else "G1_BYPASSED"
    return {
        "label": label,
        "prediction": "G1_BYPASSED",
        "S2g_dacc_zero_G1": round(s2g_da_g1, 5),
        "S2g_dacc_zero_ctrl_a": round(s2g_da_ca, 5),
        "S2g_dacc_zero_ctrl_b": round(s2g_da_cb, 5),
        "abs_diff_vs_ctrl_a": round(beyond_a, 5),
        "abs_diff_vs_ctrl_b": round(beyond_b, 5),
        "abs_mag_beyond_max_ctrl": round(mag_excess, 5),
        "label_by_mag_excess": "G1_STILL_FEEDS_THE_CHOOSERS" if trig_mag else "G1_BYPASSED",
    }


def mode_self_test() -> None:
    t0 = time.time()
    ctrls = build_control_groups()
    assert len(ctrls["CTRL_G1_a"]) == 4 and len(ctrls["CTRL_G1_b"]) == 4
    assert len(ctrls["CTRL_G3_a"]) == 3 and len(ctrls["CTRL_G3_b"]) == 3
    assert len(ctrls["CTRL_G1G3_a"]) == 7 and len(ctrls["CTRL_G1G3_b"]) == 7
    assert decide_g3_verdict(-0.5, 0.4, 0.6, -0.10, -0.02, 0.01)["label"] == "SUPPRESSION_FOLLOWS_THE_CHOICE"
    assert decide_g3_verdict(-0.5, -0.2, -0.1, -0.10, 0.0, 0.0)["label"] == "SUPPRESSORS_HAVE_THEIR_OWN_AIM"
    assert decide_g3_verdict(-0.5, 0.4, 0.6, -0.01, -0.02, 0.0)["label"] == "MIXED"
    assert decide_g1_indirect_verdict(-0.08, -0.01, 0.0)["label"] == "G1_STILL_FEEDS_THE_CHOOSERS"
    assert decide_g1_indirect_verdict(-0.02, -0.01, 0.0)["label"] == "G1_BYPASSED"
    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "script_sha256": sha256_file(Path(__file__)),
        "controls": {k: fmt_heads(v) for k, v in ctrls.items()},
        "elapsed_sec": round(time.time() - t0, 3),
    }))


def build_eval_pack(tok: Any, d10_tids: np.ndarray) -> tuple[list[dict[str, Any]], dict[str, list[int]]]:
    _, ev = p1_mod.collect_all_eval_prompts()
    tid_one = int(d10_tids[1])
    items: list[dict[str, Any]] = []
    slices: dict[str, list[int]] = {}

    def _add(sl_names: list[str], rec: dict[str, Any]) -> None:
        idx = len(items)
        items.append(rec)
        for s in sl_names:
            slices.setdefault(s, []).append(idx)

    # 1. Hint-free look-up 2a (lk2_fresh, N=1280)
    for x in ev["lk2_fresh"]:
        p = x["prompt"]
        ids = tok.encode(p, add_special_tokens=True)
        tag_r = "recent" if x["is_recent"] else "not_recent"
        sp_new = x["spans"][x["k_ans"]]
        sp_fst = x["spans"][x["stale_stmt_idxs"][0]]
        pn = locate_span_tok(tok, p, sp_new["val_s"], sp_new["val_e"], True)
        pf = locate_span_tok(tok, p, sp_fst["val_s"], sp_fst["val_e"], True)
        at = int(d10_tids[int(x["ans_val"])])
        wt = int(d10_tids[int(x["stale_vals"][0])])
        assert ids[pn] == at and ids[pf] == wt
        _add(["lk2:all_1280", f"lk2:{x['layout']}_{tag_r}"], {
            "ids": ids, "t_read": len(ids) - 1,
            "right_tid": at, "wrong_tid": wt, "mid_tid": -1, "one_tid": -1,
            "pos_right": pn, "pos_wrong": pf,
        })

    # 2. Hint-free look-up 3a (lk3_fresh, N=1280)
    for x in ev["lk3_fresh"]:
        p = x["prompt"]
        ids = tok.encode(p, add_special_tokens=True)
        tag_r = "recent" if x["is_recent"] else "not_recent"
        sp_new = x["spans"][x["k_ans"]]
        sp_fst = x["spans"][x["k_first"]]
        pn = locate_span_tok(tok, p, sp_new["val_s"], sp_new["val_e"], True)
        pf = locate_span_tok(tok, p, sp_fst["val_s"], sp_fst["val_e"], True)
        at = int(d10_tids[int(x["ans_val"])])
        wt = int(d10_tids[int(x["val_first"])])
        mt = int(d10_tids[int(x["val_mid"])])
        assert ids[pn] == at and ids[pf] == wt
        _add(["lk3:all_1280", f"lk3:{x['layout']}_{tag_r}"], {
            "ids": ids, "t_read": len(ids) - 1,
            "right_tid": at, "wrong_tid": wt, "mid_tid": mt, "one_tid": -1,
            "pos_right": pn, "pos_wrong": pf,
        })

    # 3. Scope V1 & V2 in Python (Form A commented + comment-stripped companion)
    for v in ("V1", "V2"):
        for x in ev["scope_eval"][v]["A"]:
            at = int(tok.encode(str(x["ans_str"]), add_special_tokens=False)[0])
            wt = int(tok.encode(str(x["comp_str"]), add_special_tokens=False)[0])
            p_cmt = x["prompt"]
            ids_c = tok.encode(p_cmt, add_special_tokens=True)
            # Both V1 (outer first) and V2 (outer second) query the outer-scope binding
            sp_r = x["outer_span"]
            sp_w = x["inner_span"]
            pr = locate_span_tok(tok, p_cmt, sp_r[0], sp_r[1], True)
            pw = locate_span_tok(tok, p_cmt, sp_w[0], sp_w[1], True)
            assert ids_c[pr] == at and ids_c[pw] == wt
            _add([f"scope:{v}:py_A"], {
                "ids": ids_c, "t_read": len(ids_c) - 1,
                "right_tid": at, "wrong_tid": wt, "mid_tid": -1, "one_tid": -1,
                "pos_right": pr, "pos_wrong": pw,
            })
            p_nc = p1_mod.strip_scope_comment_py(p_cmt)
            ids_nc = tok.encode(p_nc, add_special_tokens=True)
            # Locate digit tokens in stripped prompt cleanly via value match (unique outer/inner digits)
            pr_nc = next((i for i, t in enumerate(ids_nc) if t == at), -1)
            pw_nc = next((i for i, t in enumerate(ids_nc) if t == wt), -1)
            _add([f"scope:{v}:py_A_nocomment"], {
                "ids": ids_nc, "t_read": len(ids_nc) - 1,
                "right_tid": at, "wrong_tid": wt, "mid_tid": -1, "one_tid": -1,
                "pos_right": pr_nc, "pos_wrong": pw_nc,
            })

    # 4. compute_inc Form A3 (primary) & A2 (companion)
    for fm, fn in (("A3", cw_mod.to_form_a3), ("A2", cw_mod.to_form_a2)):
        for x in ev["c2"]["compute_inc"]["A"]:
            p = fn(x["prompt"])
            ids = tok.encode(p, add_special_tokens=True)
            at = int(tok.encode(str(x["ans_str"]), add_special_tokens=False)[0])
            wt = int(tok.encode(str(x["comp_str"]), add_special_tokens=False)[0])  # init_x
            # Locate init_x (right of '= ') and '+ 1'
            pos_ix = next((i for i, t in enumerate(ids) if t == wt), -1)
            pos_1 = next((i for i, t in enumerate(ids) if t == tid_one), -1)
            _add([f"cinc:{fm}"], {
                "ids": ids, "t_read": len(ids) - 1,
                "right_tid": at, "wrong_tid": wt, "mid_tid": -1, "one_tid": tid_one,
                "pos_right": pos_ix, "pos_wrong": pos_1,  # init_x / digit_1 for reference
            })

    return items, slices


def run_pass_dla_and_attn(
    model: Any,
    items: list[dict[str, Any]],
    pad_id: int,
    d10_tids: np.ndarray,
    batch_size: int = 64,
    check_decomp: bool = False,
) -> dict[str, Any]:
    """Single unperturbed pass capturing fp32 read-out, exact raw head writes (G1, G2_ref, G3),
    final-RMSNorm linear scale, and L19H4/L19H5/L20H14 attention shares."""
    import torch
    import torch.nn.functional as F
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    device = next(model.parameters()).device
    N = len(items)
    W_lm = model.lm_head.weight.detach().float()
    d10_tc = torch.tensor(d10_tids.tolist(), dtype=torch.long, device=device)
    W_d10 = W_lm.index_select(0, d10_tc)  # (10, 1024)
    norm_w = model.model.norm.weight.detach().float()
    norm_eps = float(model.model.norm.variance_epsilon)

    dla_heads = sorted(set(G1_HEADS) | set(G2_REF) | set(G3_HEADS))
    dla_by_l: dict[int, list[int]] = {}
    for l, h in dla_heads:
        dla_by_l.setdefault(l, []).append(h)

    attn_by_l: dict[int, list[int]] = {}
    for l, h in TRACK_ATTN:
        attn_by_l.setdefault(l, []).append(h)

    wo_slices: dict[tuple[int, int], Any] = {}
    for l, h in dla_heads:
        op = model.model.layers[l].self_attn.o_proj
        assert op.bias is None
        wo_slices[(l, h)] = op.weight[:, h * HEAD_DIM : (h + 1) * HEAD_DIM].detach().float()

    head_dla_d10 = {f"L{l}H{h}": np.empty((N, 10), dtype=np.float32) for l, h in dla_heads}
    w_raw_g1 = np.empty((N, D_MODEL), dtype=np.float32)
    w_raw_g3 = np.empty((N, D_MODEL), dtype=np.float32)
    top1_any = np.empty(N, dtype=np.int32)
    top1_d10 = np.empty(N, dtype=np.int32)
    attn_pr = {f"L{l}H{h}": np.zeros(N, dtype=np.float32) for l, h in TRACK_ATTN}
    attn_pw = {f"L{l}H{h}": np.zeros(N, dtype=np.float32) for l, h in TRACK_ATTN}

    ctx: dict[str, Any] = {}
    hooks = []
    saved_fwds = []
    max_decomp_err = 0.0
    max_norm_err = 0.0

    try:
        for l, hs in dla_by_l.items():
            op = model.model.layers[l].self_attn.o_proj
            def _mk_pre(li: int, hlist: list[int], op_m: Any):
                def _pre(_m, inp):
                    x = inp[0]
                    tr = ctx["tr"]
                    bi = torch.arange(tr.size(0), device=x.device)
                    xt = x[bi, tr, :].float()  # (bs, 2048)
                    for hh in hlist:
                        ctx["raw"][(li, hh)] = xt[:, hh * HEAD_DIM : (hh + 1) * HEAD_DIM] @ wo_slices[(li, hh)].T
                    if check_decomp and ctx.get("is_first") and li == 22:
                        w_all = op_m.weight.detach().float()
                        full_fp32 = F.linear(xt, w_all)
                        full_bf16 = F.linear(x[bi, tr, :], op_m.weight).float()
                        rec = sum(xt[:, h2 * HEAD_DIM : (h2 + 1) * HEAD_DIM] @ w_all[:, h2 * HEAD_DIM : (h2 + 1) * HEAD_DIM].T for h2 in range(N_HEADS_Q))
                        assert float((full_fp32 - rec).abs().max().item()) < 1e-4
                        ctx["decomp_err"] = float((full_bf16 - rec).abs().max().item())
                return _pre
            hooks.append(op.register_forward_pre_hook(_mk_pre(l, hs, op)))

        def _pre_norm_hk(_m, inp):
            x = inp[0]
            tr = ctx["tr"]
            bi = torch.arange(tr.size(0), device=x.device)
            ctx["h_pre"] = x[bi, tr, :].float()
        hooks.append(model.model.norm.register_forward_pre_hook(_pre_norm_hk))

        for l, hs in attn_by_l.items():
            attn = model.model.layers[l].self_attn
            orig_f = attn.forward
            saved_fwds.append((attn, orig_f))
            def _mk_af(li: int, hlist: list[int], of: Any):
                def _af(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kw):
                    inp_sh = hidden_states.shape[:-1]
                    hid_sh = (*inp_sh, -1, self.head_dim)
                    q_st = self.q_norm(self.q_proj(hidden_states).view(hid_sh)).transpose(1, 2)
                    k_st = self.k_norm(self.k_proj(hidden_states).view(hid_sh)).transpose(1, 2)
                    cos, sin = position_embeddings
                    q_st, k_st = apply_rotary_pos_emb(q_st, k_st, cos, sin)
                    tr, a2 = ctx["tr"], ctx["a2"]
                    bi = torch.arange(tr.size(0), device=q_st.device)
                    L_seq = k_st.size(2)
                    vk = (a2 == 1) & (torch.arange(L_seq, device=q_st.device).unsqueeze(0) <= tr.unsqueeze(1))
                    pr_t, pw_t = ctx["pr"], ctx["pw"]
                    for hh in hlist:
                        gg = hh // GQA_GROUP
                        sc = torch.bmm(q_st[bi, hh, tr, :].float().unsqueeze(1), k_st[:, gg, :, :].float().transpose(1, 2)).squeeze(1) * float(self.scaling)
                        p = F.softmax(sc.masked_fill(~vk, -1e9), dim=-1)
                        mr = pr_t >= 0; mw = pw_t >= 0
                        vr = torch.zeros(tr.size(0), dtype=torch.float32, device=q_st.device)
                        vw = torch.zeros(tr.size(0), dtype=torch.float32, device=q_st.device)
                        if mr.any():
                            vr[mr] = p[bi[mr], pr_t[mr]]
                        if mw.any():
                            vw[mw] = p[bi[mw], pw_t[mw]]
                        ctx["apr"][f"L{li}H{hh}"] = vr.cpu().numpy()
                        ctx["apw"][f"L{li}H{hh}"] = vw.cpu().numpy()
                    return of(hidden_states, position_embeddings, attention_mask, past_key_values, **kw)
                return _af
            attn.forward = types.MethodType(_mk_af(l, hs, orig_f), attn)

        with torch.inference_mode():
            for s0 in range(0, N, batch_size):
                e0 = min(N, s0 + batch_size)
                sub = items[s0:e0]
                bs = len(sub)
                ml = max(len(x["ids"]) for x in sub)
                inp = torch.full((bs, ml), pad_id, dtype=torch.long, device=device)
                am = torch.zeros((bs, ml), dtype=torch.long, device=device)
                for j, x in enumerate(sub):
                    L_j = len(x["ids"])
                    inp[j, :L_j] = torch.tensor(x["ids"], dtype=torch.long, device=device)
                    am[j, :L_j] = 1
                tr = torch.tensor([x["t_read"] for x in sub], dtype=torch.long, device=device)
                ctx["tr"] = tr; ctx["a2"] = am
                ctx["pr"] = torch.tensor([x["pos_right"] for x in sub], dtype=torch.long, device=device)
                ctx["pw"] = torch.tensor([x["pos_wrong"] for x in sub], dtype=torch.long, device=device)
                ctx["raw"] = {}; ctx["apr"] = {}; ctx["apw"] = {}; ctx["is_first"] = (s0 == 0)

                h_post = model.model(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state[torch.arange(bs, device=device), tr].float()
                h_pre = ctx["h_pre"]
                inv_r = torch.rsqrt(h_pre.pow(2).mean(dim=-1, keepdim=True) + norm_eps)
                scale = inv_r * norm_w.unsqueeze(0)
                h_bf16_rec = (model.model.norm.weight * (h_pre * inv_r).to(torch.bfloat16)).float()
                n_err_bf16 = float((h_bf16_rec - h_post).abs().max().item())
                assert n_err_bf16 < 1e-4, f"Exact bf16 RMSNorm parity err: {n_err_bf16}"
                n_err = float((h_pre * scale - h_post).abs().max().item())
                if n_err > max_norm_err:
                    max_norm_err = n_err
                if "decomp_err" in ctx:
                    max_decomp_err = max(max_decomp_err, ctx.pop("decomp_err"))

                lg = h_post @ W_lm.T
                top1_any[s0:e0] = lg.argmax(dim=-1).cpu().numpy()
                top1_d10[s0:e0] = d10_tids[lg.index_select(1, d10_tc).argmax(dim=-1).cpu().numpy()]

                rg1 = sum(ctx["raw"][lh] for lh in G1_HEADS)
                rg3 = sum(ctx["raw"][lh] for lh in G3_HEADS)
                w_raw_g1[s0:e0] = rg1.cpu().numpy()
                w_raw_g3[s0:e0] = rg3.cpu().numpy()
                for l, h in dla_heads:
                    dl = (ctx["raw"][(l, h)] * scale) @ W_d10.T
                    head_dla_d10[f"L{l}H{h}"][s0:e0] = dl.cpu().numpy()
                for hk in attn_pr:
                    attn_pr[hk][s0:e0] = ctx["apr"][hk]
                    attn_pw[hk][s0:e0] = ctx["apw"][hk]
    finally:
        for hk in hooks:
            hk.remove()
        for attn, orig_f in saved_fwds:
            attn.forward = orig_f

    assert max_norm_err < 0.5, f"RMSNorm fp32-vs-bf16 ULP err: {max_norm_err}"
    if check_decomp:
        assert max_decomp_err < 0.1, f"o_proj head decomposition err: {max_decomp_err}"
    return {
        "top1_any": top1_any,
        "top1_d10": top1_d10,
        "head_dla_d10": head_dla_d10,
        "w_raw_g1": w_raw_g1,
        "w_raw_g3": w_raw_g3,
        "attn_pr": attn_pr,
        "attn_pw": attn_pw,
        "max_norm_err": round(max_norm_err, 6),
        "max_decomp_err": round(max_decomp_err, 6),
    }


def run_pass_zero_ablate(
    model: Any,
    items: list[dict[str, Any]],
    pad_id: int,
    d10_tids: np.ndarray,
    zero_heads: tuple[tuple[int, int], ...],
    all_pos: bool,
    capture_attn: bool = False,
    batch_size: int = 64,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    device = next(model.parameters()).device
    N = len(items)
    W_lm = model.lm_head.weight.detach().float()
    d10_tc = torch.tensor(d10_tids.tolist(), dtype=torch.long, device=device)

    z_by_l: dict[int, list[int]] = {}
    for l, h in zero_heads:
        z_by_l.setdefault(l, []).append(h)

    top1_any = np.empty(N, dtype=np.int32)
    top1_d10 = np.empty(N, dtype=np.int32)
    attn_pr = {f"L{l}H{h}": np.zeros(N, dtype=np.float32) for l, h in TRACK_ATTN} if capture_attn else None
    attn_pw = {f"L{l}H{h}": np.zeros(N, dtype=np.float32) for l, h in TRACK_ATTN} if capture_attn else None

    ctx: dict[str, Any] = {}
    hooks = []
    saved_fwds = []
    try:
        for l, hs in z_by_l.items():
            op = model.model.layers[l].self_attn.o_proj
            def _mk_z(hlist: list[int]):
                def _pre(_m, inp):
                    x = inp[0].clone()
                    if all_pos:
                        for hh in hlist:
                            x[:, :, hh * HEAD_DIM : (hh + 1) * HEAD_DIM] = 0
                    else:
                        tr = ctx["tr"]
                        bi = torch.arange(tr.size(0), device=x.device)
                        for hh in hlist:
                            x[bi, tr, hh * HEAD_DIM : (hh + 1) * HEAD_DIM] = 0
                    return (x,) + inp[1:]
                return _pre
            hooks.append(op.register_forward_pre_hook(_mk_z(hs)))

        if capture_attn:
            attn_by_l: dict[int, list[int]] = {}
            for l, h in TRACK_ATTN:
                attn_by_l.setdefault(l, []).append(h)
            for l, hs in attn_by_l.items():
                attn = model.model.layers[l].self_attn
                orig_f = attn.forward
                saved_fwds.append((attn, orig_f))
                def _mk_af(li: int, hlist: list[int], of: Any):
                    def _af(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kw):
                        inp_sh = hidden_states.shape[:-1]
                        hid_sh = (*inp_sh, -1, self.head_dim)
                        q_st = self.q_norm(self.q_proj(hidden_states).view(hid_sh)).transpose(1, 2)
                        k_st = self.k_norm(self.k_proj(hidden_states).view(hid_sh)).transpose(1, 2)
                        cos, sin = position_embeddings
                        q_st, k_st = apply_rotary_pos_emb(q_st, k_st, cos, sin)
                        tr, a2 = ctx["tr"], ctx["a2"]
                        bi = torch.arange(tr.size(0), device=q_st.device)
                        L_seq = k_st.size(2)
                        vk = (a2 == 1) & (torch.arange(L_seq, device=q_st.device).unsqueeze(0) <= tr.unsqueeze(1))
                        pr_t, pw_t = ctx["pr"], ctx["pw"]
                        for hh in hlist:
                            gg = hh // GQA_GROUP
                            sc = torch.bmm(q_st[bi, hh, tr, :].float().unsqueeze(1), k_st[:, gg, :, :].float().transpose(1, 2)).squeeze(1) * float(self.scaling)
                            p = F.softmax(sc.masked_fill(~vk, -1e9), dim=-1)
                            mr = pr_t >= 0; mw = pw_t >= 0
                            vr = torch.zeros(tr.size(0), dtype=torch.float32, device=q_st.device)
                            vw = torch.zeros(tr.size(0), dtype=torch.float32, device=q_st.device)
                            if mr.any():
                                vr[mr] = p[bi[mr], pr_t[mr]]
                            if mw.any():
                                vw[mw] = p[bi[mw], pw_t[mw]]
                            ctx["apr"][f"L{li}H{hh}"] = vr.cpu().numpy()
                            ctx["apw"][f"L{li}H{hh}"] = vw.cpu().numpy()
                        return of(hidden_states, position_embeddings, attention_mask, past_key_values, **kw)
                    return _af
                attn.forward = types.MethodType(_mk_af(l, hs, orig_f), attn)

        with torch.inference_mode():
            for s0 in range(0, N, batch_size):
                e0 = min(N, s0 + batch_size)
                sub = items[s0:e0]
                bs = len(sub)
                ml = max(len(x["ids"]) for x in sub)
                inp = torch.full((bs, ml), pad_id, dtype=torch.long, device=device)
                am = torch.zeros((bs, ml), dtype=torch.long, device=device)
                for j, x in enumerate(sub):
                    L_j = len(x["ids"])
                    inp[j, :L_j] = torch.tensor(x["ids"], dtype=torch.long, device=device)
                    am[j, :L_j] = 1
                tr = torch.tensor([x["t_read"] for x in sub], dtype=torch.long, device=device)
                ctx["tr"] = tr; ctx["a2"] = am
                if capture_attn:
                    ctx["pr"] = torch.tensor([x["pos_right"] for x in sub], dtype=torch.long, device=device)
                    ctx["pw"] = torch.tensor([x["pos_wrong"] for x in sub], dtype=torch.long, device=device)
                    ctx["apr"] = {}; ctx["apw"] = {}
                h_post = model.model(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state[torch.arange(bs, device=device), tr].float()
                lg = h_post @ W_lm.T
                top1_any[s0:e0] = lg.argmax(dim=-1).cpu().numpy()
                top1_d10[s0:e0] = d10_tids[lg.index_select(1, d10_tc).argmax(dim=-1).cpu().numpy()]
                if capture_attn and attn_pr is not None and attn_pw is not None:
                    for hk in attn_pr:
                        attn_pr[hk][s0:e0] = ctx["apr"][hk]
                        attn_pw[hk][s0:e0] = ctx["apw"][hk]
    finally:
        for hk in hooks:
            hk.remove()
        for attn, orig_f in saved_fwds:
            attn.forward = orig_f

    return {"top1_any": top1_any, "top1_d10": top1_d10, "attn_pr": attn_pr, "attn_pw": attn_pw}


def summarize_slice_dla(
    mat_d10: np.ndarray,
    idxs: list[int],
    r_didx: np.ndarray,
    w_didx: np.ndarray,
    m_didx: np.ndarray,
    o_didx: np.ndarray,
) -> dict[str, float]:
    ii = np.array(idxs, dtype=np.int64)
    sub = mat_d10[ii]  # (n, 10)
    mu = sub.mean(axis=1)
    vr = sub[np.arange(len(ii)), r_didx[ii]]
    vw = sub[np.arange(len(ii)), w_didx[ii]]
    mg = vr - vw
    out = {
        "raw_right": round(float(vr.mean()), 5),
        "raw_wrong": round(float(vw.mean()), 5),
        "margin_right_minus_wrong": round(float(mg.mean()), 5),
        "c10_right": round(float((vr - mu).mean()), 5),
        "c10_wrong": round(float((vw - mu).mean()), 5),
        "frac_margin_gt0": round(float((mg > 0).mean()), 4),
        "frac_c10_right_lt0": round(float(((vr - mu) < 0).mean()), 4),
    }
    if (m_didx[ii] >= 0).all():
        vm = sub[np.arange(len(ii)), m_didx[ii]]
        out["raw_mid"] = round(float(vm.mean()), 5)
        out["c10_mid"] = round(float((vm - mu).mean()), 5)
    if (o_didx[ii] >= 0).all():
        vo = sub[np.arange(len(ii)), o_didx[ii]]
        out["raw_digit_1"] = round(float(vo.mean()), 5)
        out["c10_digit_1"] = round(float((vo - mu).mean()), 5)
        out["margin_right_minus_digit_1"] = round(float((vr - vo).mean()), 5)
    return out


def summarize_slice_acc(
    t_any: np.ndarray,
    t_d10: np.ndarray,
    idxs: list[int],
    r_tid: np.ndarray,
    w_tid: np.ndarray,
    o_tid: np.ndarray,
    d10_set: set[int],
) -> dict[str, float]:
    ii = np.array(idxs, dtype=np.int64)
    pa = t_any[ii]; pd = t_d10[ii]
    out = {
        "acc_any": round(float((pa == r_tid[ii]).mean()), 5),
        "acc_d10": round(float((pd == r_tid[ii]).mean()), 5),
        "wrong_any": round(float((pa == w_tid[ii]).mean()), 5),
        "non_digit": round(float(np.mean([int(x) not in d10_set for x in pa])), 5),
    }
    if (o_tid[ii] >= 0).all():
        out["pred_digit_1_any"] = round(float((pa == o_tid[ii]).mean()), 5)
    return out


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()
    device = torch.device("cuda:0")

    home = Path.home()
    hf_hub = Path(args.hf_hub_dir) if args.hf_hub_dir else home / ".cache/huggingface/hub"
    cr_dir = home / "systemone/saved_livesync_ckpts/chooser_retrain"
    sr_dir = home / "systemone/saved_livesync_ckpts/selective_repair"
    out_p = Path(args.out_json)

    snap_06 = hf_hub / f"models--Qwen--Qwen3-0.6B-Base/snapshots/{REV_Q06}"
    tok = AutoTokenizer.from_pretrained(str(snap_06), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    d10_tids = np.array([int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)], dtype=np.int32)
    tid_to_didx = {int(t): i for i, t in enumerate(d10_tids)}
    d10_set = set(tid_to_didx.keys())

    ctrls = build_control_groups()
    items, slices = build_eval_pack(tok, d10_tids)
    N = len(items)
    r_tid = np.array([x["right_tid"] for x in items], dtype=np.int32)
    w_tid = np.array([x["wrong_tid"] for x in items], dtype=np.int32)
    o_tid = np.array([x["one_tid"] for x in items], dtype=np.int32)
    r_didx = np.array([tid_to_didx[x["right_tid"]] for x in items], dtype=np.int64)
    w_didx = np.array([tid_to_didx[x["wrong_tid"]] for x in items], dtype=np.int64)
    m_didx = np.array([tid_to_didx[x["mid_tid"]] if x["mid_tid"] >= 0 else -1 for x in items], dtype=np.int64)
    o_didx = np.array([tid_to_didx[x["one_tid"]] if x["one_tid"] >= 0 else -1 for x in items], dtype=np.int64)
    print(f"[INIT] Built N={N} items across {len(slices)} slices", flush=True)

    arm_paths: list[tuple[str, str, Path | None]] = [("untouched", "untouched", None)]
    for sd in SEEDS_3:
        p = cr_dir / f"delta_S2_L19_KV2_s{sd}.pt"
        assert p.exists(), f"Missing {p}"
        arm_paths.append((f"S2_s{sd}", "S2", p))
    for sd in SEEDS_3:
        p = sr_dir / f"delta_S2g_s{sd}.pt"
        assert p.exists(), f"Missing {p}"
        arm_paths.append((f"S2g_s{sd}", "S2g", p))

    model = AutoModelForCausalLM.from_pretrained(str(snap_06), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to(device)
    model.eval()
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Startup logit parity assert (no double-norm)
    with torch.inference_mode():
        chk = items[:8]
        ml = max(len(x["ids"]) for x in chk)
        ic = torch.full((8, ml), pad_id, dtype=torch.long, device=device)
        ac = torch.zeros((8, ml), dtype=torch.long, device=device)
        for j, x in enumerate(chk):
            ic[j, : len(x["ids"])] = torch.tensor(x["ids"], dtype=torch.long, device=device)
            ac[j, : len(x["ids"])] = 1
        tr = torch.tensor([x["t_read"] for x in chk], dtype=torch.long, device=device)
        d10_tc = torch.tensor(d10_tids.tolist(), dtype=torch.long, device=device)
        l_ref = model(input_ids=ic, attention_mask=ac, use_cache=False).logits[torch.arange(8, device=device), tr].index_select(1, d10_tc).float()
        h_p = model.model(input_ids=ic, attention_mask=ac, use_cache=False).last_hidden_state[torch.arange(8, device=device), tr].float()
        l_chk = h_p @ model.lm_head.weight.detach().float().index_select(0, d10_tc).T
        par_diff = float((l_ref - l_chk).abs().max().item())
        assert par_diff < 0.25, f"Startup logit parity failed: {par_diff}"
        print(f"  [STARTUP PARITY OK] max|diff|={par_diff:.5f}", flush=True)

    dla_group_defs: dict[str, tuple[tuple[int, int], ...]] = {
        "G3": G3_HEADS,
        "G1_ref": G1_HEADS,
        "G1_nr200_ref": G1_NR200,
        "G1_plus_G3": G1_HEADS + G3_HEADS,
        "G2_L19H4_ref": G2_REF,
    }
    for l, h in sorted(set(G1_HEADS) | set(G3_HEADS)):
        dla_group_defs[f"L{l}H{h}"] = ((l, h),)

    zero_group_defs: dict[str, tuple[tuple[int, int], ...]] = {
        "G1": G1_HEADS,
        "CTRL_G1_a": ctrls["CTRL_G1_a"],
        "CTRL_G1_b": ctrls["CTRL_G1_b"],
        "G3": G3_HEADS,
        "CTRL_G3_a": ctrls["CTRL_G3_a"],
        "CTRL_G3_b": ctrls["CTRL_G3_b"],
        "G1_plus_G3": G1_HEADS + G3_HEADS,
        "CTRL_G1G3_a": ctrls["CTRL_G1G3_a"],
        "CTRL_G1G3_b": ctrls["CTRL_G1G3_b"],
    }
    attn_capture_groups = {"G1", "CTRL_G1_a", "CTRL_G1_b"}

    key_slices = sorted(slices.keys())
    per_arm_dla: dict[str, Any] = {}
    per_arm_acc: dict[str, Any] = {}
    per_arm_g1_attn: dict[str, Any] = {}
    raw_write_parity: dict[str, Any] = {}
    unt_w_g1: np.ndarray | None = None
    unt_w_g3: np.ndarray | None = None
    norm_errs: dict[str, Any] = {}

    for ai, (aname, _grp, dpath) in enumerate(arm_paths):
        ta = time.time()
        if dpath is None:
            model.load_state_dict(base_sd_cpu, strict=True)
        else:
            rt_mod.apply_saved_delta(model, base_sd_cpu, dpath)
        model.eval()

        res_u = run_pass_dla_and_attn(model, items, pad_id, d10_tids, batch_size=64, check_decomp=(ai == 0))
        norm_errs[aname] = {"max_norm_err": res_u["max_norm_err"], "max_decomp_err": res_u["max_decomp_err"]}
        if unt_w_g1 is None:
            unt_w_g1 = res_u["w_raw_g1"]
            unt_w_g3 = res_u["w_raw_g3"]
            raw_write_parity[aname] = {"G1_max_abs_diff_vs_unt": 0.0, "G3_max_abs_diff_vs_unt": 0.0}
        else:
            assert unt_w_g3 is not None
            raw_write_parity[aname] = {
                "G1_max_abs_diff_vs_unt": float(np.max(np.abs(res_u["w_raw_g1"] - unt_w_g1))),
                "G3_max_abs_diff_vs_unt": round(float(np.max(np.abs(res_u["w_raw_g3"] - unt_w_g3))), 6),
                "G3_mean_l2_diff_vs_unt": round(float(np.linalg.norm(res_u["w_raw_g3"] - unt_w_g3, axis=-1).mean()), 6),
            }

        # Part (a): DLA per group & head per slice
        hdla = res_u["head_dla_d10"]
        arm_d: dict[str, Any] = {}
        for dg, hs in dla_group_defs.items():
            mat = sum(hdla[f"L{l}H{h}"] for l, h in hs)
            arm_d[dg] = {sl: summarize_slice_dla(mat, slices[sl], r_didx, w_didx, m_didx, o_didx) for sl in key_slices}
        per_arm_dla[aname] = arm_d

        # Base accuracy & base attention
        arm_a: dict[str, Any] = {
            "base": {sl: summarize_slice_acc(res_u["top1_any"], res_u["top1_d10"], slices[sl], r_tid, w_tid, o_tid, d10_set) for sl in key_slices}
        }
        arm_att: dict[str, Any] = {
            "base": {
                sl: {hk: {"right": round(float(res_u["attn_pr"][hk][slices[sl]].mean()), 5),
                          "wrong": round(float(res_u["attn_pw"][hk][slices[sl]].mean()), 5)}
                     for hk in res_u["attn_pr"]}
                for sl in key_slices
            }
        }

        # Part (b): zero-ablation passes (all_pos & t_read)
        for zmode, ap_flag in (("all_pos", True), ("t_read", False)):
            for zg, hs in zero_group_defs.items():
                cap = (zg in attn_capture_groups)
                rz = run_pass_zero_ablate(model, items, pad_id, d10_tids, hs, all_pos=ap_flag, capture_attn=cap, batch_size=64)
                key_z = f"{zmode}:{zg}"
                arm_a[key_z] = {sl: summarize_slice_acc(rz["top1_any"], rz["top1_d10"], slices[sl], r_tid, w_tid, o_tid, d10_set) for sl in key_slices}
                if cap and rz["attn_pr"] is not None and rz["attn_pw"] is not None:
                    arm_att[key_z] = {
                        sl: {hk: {"right": round(float(rz["attn_pr"][hk][slices[sl]].mean()), 5),
                                  "wrong": round(float(rz["attn_pw"][hk][slices[sl]].mean()), 5)}
                             for hk in rz["attn_pr"]}
                        for sl in key_slices
                    }
        per_arm_acc[aname] = arm_a
        per_arm_g1_attn[aname] = arm_att
        py_base = arm_a["base"]["lk2:python_assign_not_recent"]["acc_any"]
        g3_m = arm_d["G3"]["lk2:python_assign_not_recent"]["margin_right_minus_wrong"]
        g3_da = arm_a["all_pos:G3"]["lk2:python_assign_not_recent"]["acc_any"] - py_base
        print(f"  [{ai+1}/7] {aname:10s} ({time.time()-ta:4.1f}s) | lk2_py_nr={py_base:.3f} G3_mg={g3_m:+.4f} dAcc_zeroG3={g3_da:+.3f} | G1_raw_diff={raw_write_parity[aname]['G1_max_abs_diff_vs_unt']:.2e}", flush=True)

    del model, base_sd_cpu
    gc.collect()
    torch.cuda.empty_cache()

    # Aggregate 3-seed group means
    grp_arms = {
        "untouched": ["untouched"],
        "S2": [f"S2_s{s}" for s in SEEDS_3],
        "S2g": [f"S2g_s{s}" for s in SEEDS_3],
    }

    def _mean_dict(dicts: list[dict[str, float]]) -> dict[str, float]:
        ks = list(dicts[0].keys())
        return {k: round(float(np.mean([d[k] for d in dicts])), 5) for k in ks}

    grp_dla: dict[str, Any] = {}
    grp_acc: dict[str, Any] = {}
    grp_dacc: dict[str, Any] = {}
    grp_g1_attn: dict[str, Any] = {}
    for gn, arms in grp_arms.items():
        grp_dla[gn] = {dg: {sl: _mean_dict([per_arm_dla[a][dg][sl] for a in arms]) for sl in key_slices} for dg in dla_group_defs}
        zkeys = list(per_arm_acc["untouched"].keys())
        grp_acc[gn] = {zk: {sl: _mean_dict([per_arm_acc[a][zk][sl] for a in arms]) for sl in key_slices} for zk in zkeys}
        grp_dacc[gn] = {
            zk: {sl: round(grp_acc[gn][zk][sl]["acc_any"] - grp_acc[gn]["base"][sl]["acc_any"], 5) for sl in key_slices}
            for zk in zkeys if zk != "base"
        }
        akeys = list(per_arm_g1_attn["untouched"].keys())
        grp_g1_attn[gn] = {
            ak: {
                sl: {hk: _mean_dict([per_arm_g1_attn[a][ak][sl][hk] for a in arms]) for hk in per_arm_g1_attn["untouched"]["base"][sl]}
                for sl in key_slices
            }
            for ak in akeys
        }

    # Locked verdicts (~17:00 PT Item 1a & 1c)
    verdicts_g3: dict[str, Any] = {}
    verdicts_g1: dict[str, Any] = {}
    for p_sl in ("lk2:python_assign_not_recent", "lk3:python_assign_not_recent"):
        for zm in ("all_pos", "t_read"):
            vk = f"{p_sl}|{zm}"
            verdicts_g3[vk] = decide_g3_verdict(
                grp_dla["untouched"]["G3"][p_sl]["margin_right_minus_wrong"],
                grp_dla["S2"]["G3"][p_sl]["margin_right_minus_wrong"],
                grp_dla["S2g"]["G3"][p_sl]["margin_right_minus_wrong"],
                grp_dacc["S2g"][f"{zm}:G3"][p_sl],
                grp_dacc["S2g"][f"{zm}:CTRL_G3_a"][p_sl],
                grp_dacc["S2g"][f"{zm}:CTRL_G3_b"][p_sl],
            )
            verdicts_g1[vk] = decide_g1_indirect_verdict(
                grp_dacc["S2g"][f"{zm}:G1"][p_sl],
                grp_dacc["S2g"][f"{zm}:CTRL_G1_a"][p_sl],
                grp_dacc["S2g"][f"{zm}:CTRL_G1_b"][p_sl],
            )

    max_g1_parity = max(v["G1_max_abs_diff_vs_unt"] for v in raw_write_parity.values())
    assert max_g1_parity < 1e-4, f"Unexpected G1 raw-write diff across identical L0-L18: {max_g1_parity}"

    report = {
        "status": "OK",
        "experiment": "WHAT_DO_THE_SUPPRESSORS_PUSH_DOWN",
        "authority_ref": "Author Notes 2026-12-06 ~16:40 PT, ~17:00 PT Item 1 (G3-only verdict, G1 parity + indirect), ~17:05 PT Item 2",
        "fp32_readout_note": "Single-token accuracy uses the fp32 read-out, which matches fp64 on 400 of 400 items; the bf16 read-out matches on 379 (bs=32).",
        "pair_silenced_cinc_ref_7b15083": {"A2": 0.775, "A3": 0.581},
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__)),
        "startup_logit_parity_max_abs_diff": round(par_diff, 6),
        "norm_and_decomp_parity": norm_errs,
        "provenance": {
            "branch": "exp256/zero-damage-shape-transfer",
            "head_function_map_commit": "5be00dc",
            "head_function_map_report": "exploratory_qwen06b_head_function_map_report.json (SHA 87b97af4d2b0...)",
            "split_eight_commit": "b882d65",
            "split_eight_report": "exploratory_qwen06b_addon_3a_split_eight_report.json (SHA ac8aa6955006...)",
            "selector_pool_commit": "a9a921f",
            "groups": {
                "G1_L17_L18": fmt_heads(G1_HEADS),
                "G1_nr200_subset": fmt_heads(G1_NR200),
                "G2_L19_ref_only": fmt_heads(G2_REF),
                "G3_L21_L22": fmt_heads(G3_HEADS),
                "controls_rng_seed": CTRL_RNG_SEED,
                **{k: fmt_heads(v) for k, v in ctrls.items()},
            },
        },
        "delta_sha256s": {a: (None if p is None else sha256_file(p)) for a, _, p in arm_paths},
        "item_1b_G1_raw_write_parity": {
            "max_abs_diff_all_models_all_3520_items": max_g1_parity,
            "by_arm": raw_write_parity,
        },
        "item_1a_G3_verdicts": verdicts_g3,
        "item_1c_G1_indirect_verdicts": verdicts_g1,
        "slice_counts": {k: len(v) for k, v in sorted(slices.items())},
        "group_3seed_dla": grp_dla,
        "group_3seed_acc": grp_acc,
        "group_3seed_dacc_vs_base": grp_dacc,
        "group_3seed_g1_zero_chooser_attn": grp_g1_attn,
        "per_arm_dla": per_arm_dla,
        "per_arm_acc": per_arm_acc,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    r_sha = sha256_file(out_p)
    print("\n=== SUMMARY VERDICTS ===", flush=True)
    print(f"G1 raw-write parity max|diff| = {max_g1_parity:.3e}", flush=True)
    for k, v in verdicts_g3.items():
        print(f"  G3 [{k}]: {v['label']} | unt={v['unt_G3_margin']:+.4f} S2={v['S2_G3_margin']:+.4f} S2g={v['S2g_G3_margin']:+.4f} | dAcc G3={v['S2g_dacc_zero_G3']:+.4f} cA={v['S2g_dacc_zero_ctrl_a']:+.4f} cB={v['S2g_dacc_zero_ctrl_b']:+.4f}", flush=True)
    for k, v in verdicts_g1.items():
        print(f"  G1 [{k}]: {v['label']} | dAcc G1={v['S2g_dacc_zero_G1']:+.4f} cA={v['S2g_dacc_zero_ctrl_a']:+.4f} cB={v['S2g_dacc_zero_ctrl_b']:+.4f}", flush=True)
    print(f"[DONE] Wrote {out_p.name} ({out_p.stat().st_size/1024:.1f} KB, sha={r_sha}) in {report['elapsed_sec']:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument("--hf-hub-dir", default="")
    ap.add_argument("--out-json", default=str(OUT_DIR_DEFAULT / "exploratory_suppressors_push_down_report.json"))
    args = ap.parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
