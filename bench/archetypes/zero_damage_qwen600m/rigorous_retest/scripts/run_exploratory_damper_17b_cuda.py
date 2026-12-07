#!/usr/bin/env python3
"""DAMPER ON THE 1.7B (Author Note 2026-12-06 ~19:45 PT Item 4; forward-only, no download).

Untouched Qwen3-1.7B-Base (ea980cb0...; 28L, d=2048, 16Q/8KV, hd=128):
  - CAUTION: 0.6B and 1.7B share head addresses (ADDRESS MATCH = SHARED_LAYOUT, r=0.95-0.97,
    full-shuffle max 0.344, 7b15083) and count as ONE LINEAGE (not independent!).
  - Ranks all 64 heads at L21..L24 by direct c10 logit push on the digit that top chooser-type
    heads (L19H5, L20H14) attend to most, on lk2 python_assign and prose_ledger not_recent.
  - Evaluates top-3 ranked damper group (TOP3_DAMP) AND 0.6B matched-address G3={L21H10,L22H7,L22H8}
    for c10 push (attended vs other candidate) and zeroing d_acc (all_pos & t_read) on lk2
    (py_nr, prose_nr, kv_nr, tbl_nr, all_1280) and compute_inc A3 (+ A2), vs two disjoint
    layer/size-matched random controls (seed=20261297).
  - Explicit WORSE label included per ~19:45 PT Item 1e.

Single-token accuracy uses fp32 read-out (matches fp64 on 400/400 items on 0.6B; bf16 379).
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
from collections import Counter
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
import run_exploratory_clean_wording_and_hint_cuda as cw_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_selective_repair_part1_cuda as p1_mod  # noqa: E402

REV_Q17 = "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"
CTRL_RNG_SEED = 20261297
RANK_LAYERS = (21, 22, 23, 24)
CHOOSER_PAIR = ((19, 5), (20, 14))
G3_ADDR_06B = ((21, 10), (22, 7), (22, 8))
N_HEADS_Q = 16
HEAD_DIM = 128
GQA_GROUP = 2


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def sample_two_controls(
    target: tuple[tuple[int, int], ...],
    forbidden: set[tuple[int, int]],
    rng: random.Random,
) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
    by_l = Counter(l for l, _ in target)
    a_l, b_l = [], []
    for l in sorted(by_l):
        k = by_l[l]
        av = [h for h in range(N_HEADS_Q) if (l, h) not in forbidden]
        assert len(av) >= 2 * k
        pk = rng.sample(av, 2 * k)
        a_l.extend((l, h) for h in sorted(pk[:k]))
        b_l.extend((l, h) for h in sorted(pk[k:]))
    return tuple(a_l), tuple(b_l)


def decide_17b_verdict(
    py_att: float, py_oth: float,
    pr_att: float, pr_oth: float,
    cinc_da: float, cinc_ca: float, cinc_cb: float,
) -> dict[str, Any]:
    # Push down attended digit >= 2x push on other candidate (check both abs(oth) & neg-only max(0,-oth))
    py_2x_abs = bool(py_att < 0.0 and (-py_att) >= 2.0 * abs(py_oth))
    pr_2x_abs = bool(pr_att < 0.0 and (-pr_att) >= 2.0 * abs(pr_oth))
    py_2x_neg = bool(py_att < 0.0 and (-py_att) >= 2.0 * max(0.0, -py_oth))
    pr_2x_neg = bool(pr_att < 0.0 and (-pr_att) >= 2.0 * max(0.0, -pr_oth))
    cinc_lowers = bool(cinc_da < 0.0 and cinc_da < min(cinc_ca, cinc_cb))
    cinc_raises = bool(cinc_da > 0.0 and cinc_da > max(cinc_ca, cinc_cb))

    if (py_att > 0.0 and pr_att > 0.0) or cinc_raises:
        lbl = "WORSE"
    elif py_2x_abs and pr_2x_abs and cinc_lowers:
        lbl = "DAMPER_ALSO_IN_1.7B"
    elif (not py_2x_abs) and (not pr_2x_abs) and (not cinc_lowers):
        lbl = "NO_DAMPER"
    else:
        lbl = "MIXED"
    return {
        "label": lbl,
        "prediction": "DAMPER_ALSO_IN_1.7B",
        "py_c10_attended": round(py_att, 5), "py_c10_other": round(py_oth, 5), "py_2x_abs": py_2x_abs, "py_2x_neg": py_2x_neg,
        "pr_c10_attended": round(pr_att, 5), "pr_c10_other": round(pr_oth, 5), "pr_2x_abs": pr_2x_abs, "pr_2x_neg": pr_2x_neg,
        "cinc_A3_dacc": round(cinc_da, 5), "cinc_A3_ctrl_a": round(cinc_ca, 5), "cinc_A3_ctrl_b": round(cinc_cb, 5),
        "cinc_lowers_beyond_both_ctrls": cinc_lowers,
    }


def mode_self_test() -> None:
    t0 = time.time()
    assert decide_17b_verdict(-0.5, -0.1, -0.6, -0.2, -0.10, -0.01, 0.0)["label"] == "DAMPER_ALSO_IN_1.7B"
    assert decide_17b_verdict(-0.1, -0.2, -0.1, -0.2, 0.0, 0.0, 0.0)["label"] == "NO_DAMPER"
    assert decide_17b_verdict(-0.5, -0.1, -0.6, -0.2, +0.08, 0.0, 0.01)["label"] == "WORSE"
    assert decide_17b_verdict(-0.5, -0.1, -0.2, -0.2, -0.10, 0.0, 0.0)["label"] == "MIXED"
    print(json.dumps({"status": "SELF_TEST_PASS", "script_sha256": sha256_file(Path(__file__)), "elapsed_sec": round(time.time() - t0, 3)}))


def capture_chooser_and_64head_dla(
    model: Any,
    ids_l: list[list[int]],
    pn_l: list[int],
    pf_l: list[int],
    pad_id: int,
    d10_tids: np.ndarray,
    batch_size: int = 32,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    device = next(model.parameters()).device
    N = len(ids_l)
    W_lm = model.lm_head.weight.detach().float()
    d10_tc = torch.tensor(d10_tids.tolist(), dtype=torch.long, device=device)
    W_d10 = W_lm.index_select(0, d10_tc)
    norm_w = model.model.norm.weight.detach().float()
    norm_eps = float(model.model.norm.variance_epsilon)

    dla_64 = {f"L{l}H{h}": np.empty((N, 10), dtype=np.float32) for l in RANK_LAYERS for h in range(N_HEADS_Q)}
    wo_l = {l: model.model.layers[l].self_attn.o_proj.weight.detach().float() for l in RANK_LAYERS}
    ch_new = np.zeros(N, dtype=np.float32)
    ch_fst = np.zeros(N, dtype=np.float32)
    top1 = np.empty(N, dtype=np.int32)

    ctx: dict[str, Any] = {}
    hooks = []
    saved = []
    try:
        for l, hh in CHOOSER_PAIR:
            attn = model.model.layers[l].self_attn
            of = attn.forward; saved.append((attn, of))
            def _mk_ch(h_idx: int, orig_f: Any):
                def _af(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kw):
                    inp_sh = hidden_states.shape[:-1]; hid_sh = (*inp_sh, -1, self.head_dim)
                    q_st = self.q_norm(self.q_proj(hidden_states).view(hid_sh)).transpose(1, 2)
                    k_st = self.k_norm(self.k_proj(hidden_states).view(hid_sh)).transpose(1, 2)
                    cos, sin = position_embeddings
                    q_st, k_st = apply_rotary_pos_emb(q_st, k_st, cos, sin)
                    tr, a2 = ctx["tr"], ctx["a2"]; bi = torch.arange(tr.size(0), device=q_st.device)
                    vk = (a2 == 1) & (torch.arange(k_st.size(2), device=q_st.device).unsqueeze(0) <= tr.unsqueeze(1))
                    sc = torch.bmm(q_st[bi, h_idx, tr, :].float().unsqueeze(1), k_st[:, h_idx // GQA_GROUP, :, :].float().transpose(1, 2)).squeeze(1) * float(self.scaling)
                    p = F.softmax(sc.masked_fill(~vk, -1e9), dim=-1)
                    ctx["cn"] += p[bi, ctx["pn"]].cpu().numpy() * 0.5
                    ctx["cf"] += p[bi, ctx["pf"]].cpu().numpy() * 0.5
                    return orig_f(hidden_states, position_embeddings, attention_mask, past_key_values, **kw)
                return _af
            attn.forward = types.MethodType(_mk_ch(hh, of), attn)

        for l in RANK_LAYERS:
            op = model.model.layers[l].self_attn.o_proj
            assert op.bias is None
            def _mk_o(li: int):
                def _pre(_m, inp):
                    x = inp[0]; tr = ctx["tr"]
                    ctx["xt"][li] = x[torch.arange(tr.size(0), device=x.device), tr, :].float()
                return _pre
            hooks.append(op.register_forward_pre_hook(_mk_o(l)))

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
                ctx["tr"] = tr; ctx["a2"] = am; ctx["xt"] = {}
                ctx["pn"] = torch.tensor(pn_l[s0:e0], dtype=torch.long, device=device)
                ctx["pf"] = torch.tensor(pf_l[s0:e0], dtype=torch.long, device=device)
                ctx["cn"] = np.zeros(bs, dtype=np.float32); ctx["cf"] = np.zeros(bs, dtype=np.float32)
                hp = model.model(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state[torch.arange(bs, device=device), tr].float()
                top1[s0:e0] = (hp @ W_lm.T).argmax(dim=-1).cpu().numpy()
                ch_new[s0:e0] = ctx["cn"]; ch_fst[s0:e0] = ctx["cf"]

                hpre = ctx["h_pre"]
                inv_r = torch.rsqrt(hpre.pow(2).mean(dim=-1, keepdim=True) + norm_eps)
                assert float(((model.model.norm.weight * (hpre * inv_r).to(torch.bfloat16)).float() - hp).abs().max().item()) < 1e-4
                scale = inv_r * norm_w.unsqueeze(0)
                for l in RANK_LAYERS:
                    xt = ctx["xt"][l]; W_o = wo_l[l]
                    for h in range(N_HEADS_Q):
                        wr = xt[:, h * HEAD_DIM : (h + 1) * HEAD_DIM] @ W_o[:, h * HEAD_DIM : (h + 1) * HEAD_DIM].T
                        dla_64[f"L{l}H{h}"][s0:e0] = ((wr * scale) @ W_d10.T).cpu().numpy()
    finally:
        for hk in hooks:
            hk.remove()
        for attn, of in saved:
            attn.forward = of

    return {"dla_64": dla_64, "ch_new": ch_new, "ch_fst": ch_fst, "top1": top1}


def eval_zero_acc(
    model: Any,
    ids_l: list[list[int]],
    pad_id: int,
    zero_heads: tuple[tuple[int, int], ...] | None,
    all_pos: bool = True,
    batch_size: int = 32,
) -> np.ndarray:
    import torch

    device = next(model.parameters()).device
    N = len(ids_l)
    W_lm = model.lm_head.weight.detach().float()
    top1 = np.empty(N, dtype=np.int32)
    ctx: dict[str, Any] = {}
    hooks = []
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
        with torch.inference_mode():
            for s0 in range(0, N, batch_size):
                e0 = min(N, s0 + batch_size); sub = ids_l[s0:e0]; bs = len(sub)
                ml = max(len(x) for x in sub)
                inp = torch.full((bs, ml), pad_id, dtype=torch.long, device=device)
                am = torch.zeros((bs, ml), dtype=torch.long, device=device)
                for j, x in enumerate(sub):
                    inp[j, : len(x)] = torch.tensor(x, dtype=torch.long, device=device); am[j, : len(x)] = 1
                tr = torch.tensor([len(x) - 1 for x in sub], dtype=torch.long, device=device)
                ctx["tr"] = tr
                hp = model.model(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state[torch.arange(bs, device=device), tr].float()
                top1[s0:e0] = (hp @ W_lm.T).argmax(dim=-1).cpu().numpy()
    finally:
        for hk in hooks:
            hk.remove()
    return top1


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()
    device = torch.device("cuda:0")

    home = Path.home()
    snap = (Path(args.hf_hub_dir) if args.hf_hub_dir else home / ".cache/huggingface/hub") / f"models--Qwen--Qwen3-1.7B-Base/snapshots/{REV_Q17}"
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    d10_tids = np.array([int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)], dtype=np.int32)
    tid_to_di = {int(t): i for i, t in enumerate(d10_tids)}

    # Ranking set: lk2 screen 2a (20261245); eval set: fresh lk2 (lk2_fresh 1280) + cinc A3/A2 (160 each)
    s2_all = gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=160)
    _, ev = p1_mod.collect_all_eval_prompts()
    lk2_fresh = ev["lk2_fresh"]
    cinc_a = ev["c2"]["compute_inc"]["A"]

    def _prep_lk2(its: list[dict[str, Any]]) -> dict[str, Any]:
        ids = [tok.encode(x["prompt"], add_special_tokens=True) for x in its]
        ans = np.array([int(d10_tids[int(x["ans_val"])]) for x in its], dtype=np.int32)
        fst = np.array([int(d10_tids[int(x["stale_vals"][0])]) for x in its], dtype=np.int32)
        pn, pf = [], []
        for x in its:
            p = x["prompt"]
            sn = x["spans"][int(x["k_ans"])]; s0 = x["spans"][int(x["stale_stmt_idxs"][0])]
            pn.append(fb_mod.locate_single_char_tok(tok, p, int(sn["val_s"]), int(sn["val_e"]), str(x["ans_val"])))
            pf.append(fb_mod.locate_single_char_tok(tok, p, int(s0["val_s"]), int(s0["val_e"]), str(x["stale_vals"][0])))
        return {"ids": ids, "ans_tid": ans, "fst_tid": fst, "ans_di": np.array([tid_to_di[int(t)] for t in ans]), "fst_di": np.array([tid_to_di[int(t)] for t in fst]), "pn": pn, "pf": pf}

    py_rk = _prep_lk2([x for x in s2_all if x["layout"] == "python_assign" and not x["is_recent"]])
    pr_rk = _prep_lk2([x for x in s2_all if x["layout"] == "prose_ledger" and not x["is_recent"]])
    py_fr = _prep_lk2([x for x in lk2_fresh if x["layout"] == "python_assign" and not x["is_recent"]])
    pr_fr = _prep_lk2([x for x in lk2_fresh if x["layout"] == "prose_ledger" and not x["is_recent"]])

    model = AutoModelForCausalLM.from_pretrained(str(snap), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to(device)
    model.eval()

    # Startup logit parity assert
    chk = py_rk["ids"][:8]; ml = max(len(x) for x in chk)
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
    print(f"[STARTUP PARITY OK] 1.7B max|diff|={par_diff:.5f}", flush=True)

    # Capture 64-head DLA on ranking (2a) & fresh (lk2_fresh)
    rk_py = capture_chooser_and_64head_dla(model, py_rk["ids"], py_rk["pn"], py_rk["pf"], pad_id, d10_tids)
    rk_pr = capture_chooser_and_64head_dla(model, pr_rk["ids"], pr_rk["pn"], pr_rk["pf"], pad_id, d10_tids)
    fr_py = capture_chooser_and_64head_dla(model, py_fr["ids"], py_fr["pn"], py_fr["pf"], pad_id, d10_tids)
    fr_pr = capture_chooser_and_64head_dla(model, pr_fr["ids"], pr_fr["pn"], pr_fr["pf"], pad_id, d10_tids)

    def _att_stats(cap: dict[str, Any], dat: dict[str, Any], heads: list[tuple[int, int]]) -> dict[str, float]:
        mat = sum(cap["dla_64"][f"L{l}H{h}"] for l, h in heads)
        mu = mat.mean(axis=1)
        ii = np.arange(len(mu))
        pick_new = cap["ch_new"] >= cap["ch_fst"]
        att_di = np.where(pick_new, dat["ans_di"], dat["fst_di"])
        oth_di = np.where(pick_new, dat["fst_di"], dat["ans_di"])
        va = mat[ii, att_di] - mu; vo = mat[ii, oth_di] - mu
        vn = mat[ii, dat["ans_di"]] - mu; vf = mat[ii, dat["fst_di"]] - mu
        return {
            "c10_attended": round(float(va.mean()), 5),
            "c10_other": round(float(vo.mean()), 5),
            "c10_newest": round(float(vn.mean()), 5),
            "c10_first": round(float(vf.mean()), 5),
            "frac_chooser_attends_newest": round(float(pick_new.mean()), 4),
        }

    # Rank all 64 heads on screen 2a (py_nr + prose_nr mean c10_attended, most negative first)
    all_64 = []
    for l in RANK_LAYERS:
        for h in range(N_HEADS_Q):
            sp_ = _att_stats(rk_py, py_rk, [(l, h)])
            sr_ = _att_stats(rk_pr, pr_rk, [(l, h)])
            all_64.append({
                "head": f"L{l}H{h}", "layer": l, "h": h,
                "mean_c10_attended": round(0.5 * (sp_["c10_attended"] + sr_["c10_attended"]), 5),
                "py_c10_att": sp_["c10_attended"], "py_c10_oth": sp_["c10_other"],
                "pr_c10_att": sr_["c10_attended"], "pr_c10_oth": sr_["c10_other"],
            })
    all_64.sort(key=lambda r: r["mean_c10_attended"])
    top3_t = tuple(sorted((r["layer"], r["h"]) for r in all_64[:3]))
    print("  [TOP-8 L21-24 1.7B heads (most neg c10_att)]:", [(r["head"], r["mean_c10_attended"], r["py_c10_att"], r["pr_c10_att"]) for r in all_64[:8]], flush=True)
    print(f"  [CHOOSER frac_newest] 2a py={float((rk_py['ch_new']>=rk_py['ch_fst']).mean()):.3f} (acc={float((rk_py['top1']==py_rk['ans_tid']).mean()):.3f}) | pr={float((rk_pr['ch_new']>=rk_pr['ch_fst']).mean()):.3f} (acc={float((rk_pr['top1']==pr_rk['ans_tid']).mean()):.3f})", flush=True)

    # Sample 2 disjoint layer/size-matched controls for TOP3_DAMP & for G3_ADDR_06B
    rng = random.Random(CTRL_RNG_SEED)
    forb = set(top3_t) | set(G3_ADDR_06B) | {(19, 4), (19, 5), (20, 14), (21, 8)}
    t3_ca, t3_cb = sample_two_controls(top3_t, forb, rng)
    g3_ca, g3_cb = sample_two_controls(G3_ADDR_06B, forb | set(t3_ca) | set(t3_cb), rng)

    # Build combined zeroing eval pack (lk2_fresh 1280 + cinc A3 160 + cinc A2 160 = 1600 items)
    ev_ids: list[list[int]] = []
    ev_ans: list[int] = []
    sl_idx: dict[str, list[int]] = {}
    def _add(names: list[str], p: str, ans_tid: int) -> None:
        i = len(ev_ids); ev_ids.append(tok.encode(p, add_special_tokens=True)); ev_ans.append(ans_tid)
        for nm in names:
            sl_idx.setdefault(nm, []).append(i)
    for x in lk2_fresh:
        rt = "r" if x["is_recent"] else "nr"
        _add(["lk2_fresh:all_1280", f"lk2_fresh:{x['layout']}_{rt}"], x["prompt"], int(d10_tids[int(x["ans_val"])]))
    for x in s2_all:
        if x["layout"] in ("python_assign", "prose_ledger") and not x["is_recent"]:
            _add([f"s2a:{x['layout']}_nr"], x["prompt"], int(d10_tids[int(x["ans_val"])]))
    for x in cinc_a:
        at = int(tok.encode(str(x["ans_str"]), add_special_tokens=False)[0])
        _add(["cinc:A3"], cw_mod.to_form_a3(x["prompt"]), at)
        _add(["cinc:A2"], cw_mod.to_form_a2(x["prompt"]), at)
    ev_ans_np = np.array(ev_ans, dtype=np.int32)

    z_defs = {
        "TOP3_DAMP": top3_t,
        "CTRL_TOP3_a": t3_ca,
        "CTRL_TOP3_b": t3_cb,
        "G3_ADDR_06B": G3_ADDR_06B,
        "CTRL_G3_a": g3_ca,
        "CTRL_G3_b": g3_cb,
    }
    base_t1 = eval_zero_acc(model, ev_ids, pad_id, None, True)
    base_acc = {k: round(float((base_t1[v] == ev_ans_np[v]).mean()), 5) for k, v in sorted(sl_idx.items())}
    zero_acc: dict[str, Any] = {}
    zero_dacc: dict[str, Any] = {}
    for zm, ap_f in (("all_pos", True), ("t_read", False)):
        za, zda = {}, {}
        for gn, hs in z_defs.items():
            t1 = eval_zero_acc(model, ev_ids, pad_id, hs, ap_f)
            za[gn] = {k: round(float((t1[v] == ev_ans_np[v]).mean()), 5) for k, v in sorted(sl_idx.items())}
            zda[gn] = {k: round(za[gn][k] - base_acc[k], 5) for k in za[gn]}
        zero_acc[zm] = za; zero_dacc[zm] = zda

    # Group DLA stats on both ranking (2a) & held-out fresh (lk2_fresh)
    grp_dla = {}
    for gn, hs in (("TOP3_DAMP", top3_t), ("G3_ADDR_06B", G3_ADDR_06B), ("L22H7", ((22, 7),)), ("L22H8", ((22, 8),))):
        hl = list(hs)
        grp_dla[gn] = {
            "s2a_py_nr": _att_stats(rk_py, py_rk, hl),
            "s2a_pr_nr": _att_stats(rk_pr, pr_rk, hl),
            "fresh_py_nr": _att_stats(fr_py, py_fr, hl),
            "fresh_pr_nr": _att_stats(fr_pr, pr_fr, hl),
        }

    del model
    gc.collect()
    torch.cuda.empty_cache()

    verdicts = {}
    for gn, ca, cb in (("TOP3_DAMP", "CTRL_TOP3_a", "CTRL_TOP3_b"), ("G3_ADDR_06B", "CTRL_G3_a", "CTRL_G3_b")):
        for dtag in ("fresh", "s2a"):
            for zm in ("all_pos", "t_read"):
                verdicts[f"{gn}|{dtag}|{zm}"] = decide_17b_verdict(
                    grp_dla[gn][f"{dtag}_py_nr"]["c10_attended"], grp_dla[gn][f"{dtag}_py_nr"]["c10_other"],
                    grp_dla[gn][f"{dtag}_pr_nr"]["c10_attended"], grp_dla[gn][f"{dtag}_pr_nr"]["c10_other"],
                    zero_dacc[zm][gn]["cinc:A3"], zero_dacc[zm][ca]["cinc:A3"], zero_dacc[zm][cb]["cinc:A3"],
                )

    out_p = Path(args.out_json)
    rep = {
        "status": "OK",
        "experiment": "DAMPER_ON_THE_1_7B",
        "authority_ref": "Author Note 2026-12-06 ~19:45 PT Item 4 (and Item 1e explicit WORSE label)",
        "lineage_caution": "Qwen3-0.6B-Base and Qwen3-1.7B-Base share head addresses (ADDRESS MATCH = SHARED_LAYOUT, r=0.95-0.97, full-shuffle max 0.344, 7b15083) and are NOT counted as independent — they are ONE lineage.",
        "fp32_readout_note": "Single-token accuracy uses the fp32 read-out (matches fp64 on 400/400 items on 0.6B; bf16 matches 379, bs=32).",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__)),
        "startup_logit_parity_max_abs_diff": round(par_diff, 6),
        "model": f"Qwen/Qwen3-1.7B-Base@{REV_Q17[:12]}",
        "groups": {k: [f"L{l}H{h}" for l, h in v] for k, v in z_defs.items()},
        "ctrl_rng_seed": CTRL_RNG_SEED,
        "verdicts": verdicts,
        "group_dla_attended_vs_other": grp_dla,
        "base_acc": base_acc,
        "zero_dacc": zero_dacc,
        "zero_acc": zero_acc,
        "ranked_64_heads_L21_L24_on_s2a": all_64,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2) + "\n")
    print(f"\n=== 1.7B BASE === cinc:A3={base_acc['cinc:A3']:.3f} lk2_py={base_acc['lk2_fresh:python_assign_nr']:.3f} lk2_pr={base_acc['lk2_fresh:prose_ledger_nr']:.3f} all={base_acc['lk2_fresh:all_1280']:.3f}", flush=True)
    for k, v in verdicts.items():
        if k.endswith("|all_pos"):
            print(f"  {k:26s}: {v['label']} | py={v['py_c10_attended']:+.3f}/{v['py_c10_other']:+.3f} pr={v['pr_c10_attended']:+.3f}/{v['pr_c10_other']:+.3f} | cInc d={v['cinc_A3_dacc']:+.3f} (c {v['cinc_A3_ctrl_a']:+.3f}/{v['cinc_A3_ctrl_b']:+.3f})", flush=True)
    print(f"[DONE] Wrote {out_p.name} ({out_p.stat().st_size/1024:.1f} KB, sha={sha256_file(out_p)}) in {rep['elapsed_sec']:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument("--hf-hub-dir", default="")
    ap.add_argument("--out-json", default=str(OUT_DIR_DEFAULT / "exploratory_damper_17b_report.json"))
    args = ap.parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
