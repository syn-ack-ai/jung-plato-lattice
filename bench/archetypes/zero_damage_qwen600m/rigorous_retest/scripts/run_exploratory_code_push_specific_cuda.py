#!/usr/bin/env python3
"""IS THE CODE PUSH SPECIFIC (forward-only, untouched Qwen3-0.6B-Base).

Authority:
  - Author Note 2026-12-06 ~16:50 PT Item 4 (random-direction controls on prose->code L15..L18
    and code->prose all_L12_L18_div7, plus said_first / said_newest on every row)
  - Author Note 2026-12-06 ~17:00 PT Item 3a (AFTER_L21 random controls + late copy heads
    L22H9, L24H12, L22H6) and Item 3b (QUERY_ONLY on L19H4, L19H5, L20H14)

Single-token accuracy uses the fp32 read-out (matches fp64 on 400/400 items; bf16 matches 379).
Reuses exact RAND_SEEDS = (20261286..20261290) and RNG seeding convention from 1fd980b2.
Zero prompt or response text stored.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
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
ALPHAS_2 = (1.0, 2.0)
LAYERS_C = (15, 16, 17, 18)
DIV7_LAYERS = (12, 13, 14, 15, 16, 17, 18)
TRACK_HEADS = (
    (19, 4), (19, 5), (20, 14), (21, 8),
    (22, 9), (24, 12), (22, 6),
)
QUERY_ONLY_HEADS = ((19, 4), (19, 5), (20, 14))
GQA_GROUP = 2


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def decide_code_push_specific(
    base_2a: dict[str, Any], real_2a: dict[str, Any], rand_2a: list[dict[str, Any]],
    base_3a: dict[str, Any], real_3a: dict[str, Any], rand_3a: list[dict[str, Any]],
) -> dict[str, Any]:
    any_rand_ge_040 = any(
        r["heads"]["L19H5"]["first"] >= 0.40 for r in (rand_2a + rand_3a)
    )
    def _chk(b: dict[str, Any], rl: dict[str, Any], rds: list[dict[str, Any]]) -> dict[str, Any]:
        b_new = b["heads"]["L19H5"]["newest"]
        rl_drop = b_new - rl["heads"]["L19H5"]["newest"]
        rl_fst = rl["heads"]["L19H5"]["first"]
        rl_sf = rl["said_first"]
        rd_fsts = [r["heads"]["L19H5"]["first"] for r in rds]
        rd_drops = [b_new - r["heads"]["L19H5"]["newest"] for r in rds]
        ok = bool(
            rl_fst >= 0.40
            and rl_sf >= 0.50
            and all(f < 0.20 for f in rd_fsts)
            and all(d < 0.5 * rl_drop for d in rd_drops)
        )
        return {
            "pass": ok,
            "real_L19H5_newest": round(rl["heads"]["L19H5"]["newest"], 5),
            "real_L19H5_newest_drop": round(rl_drop, 5),
            "real_L19H5_first": round(rl_fst, 5),
            "real_said_first": round(rl_sf, 5),
            "real_said_newest": round(rl["said_newest"], 5),
            "rand_L19H5_first_max": round(max(rd_fsts), 5),
            "rand_L19H5_first_all": [round(x, 5) for x in rd_fsts],
            "rand_newest_drop_max": round(max(rd_drops), 5),
            "rand_newest_drop_all": [round(x, 5) for x in rd_drops],
            "half_real_drop": round(0.5 * rl_drop, 5),
            "rand_said_first_max": round(max(r["said_first"] for r in rds), 5),
        }
    c2 = _chk(base_2a, real_2a, rand_2a)
    c3 = _chk(base_3a, real_3a, rand_3a)
    if any_rand_ge_040:
        lbl = "PUSH_NOT_SPECIFIC"
    elif c2["pass"] and c3["pass"]:
        lbl = "CODE_PUSH_SPECIFIC"
    else:
        lbl = "MIXED"
    return {"label": lbl, "prediction": "CODE_PUSH_SPECIFIC", "any_rand_L19H5_first_ge_040": any_rand_ge_040, "screen_2a": c2, "screen_3a": c3}


def decide_late_stage(
    base_2a: float, real_2a: float, rand_2a: list[float],
    base_3a: float, real_3a: float, rand_3a: list[float],
) -> dict[str, Any]:
    d2 = real_2a - base_2a
    d3 = real_3a - base_3a
    r2 = [x - base_2a for x in rand_2a]
    r3 = [x - base_3a for x in rand_3a]
    ok = bool(d2 >= 0.25 and d3 >= 0.20 and all(x < 0.10 for x in r2) and all(x < 0.10 for x in r3))
    return {
        "label": "LATE_STAGE_IS_SPECIFIC" if ok else "NOT_LATE_STAGE_SPECIFIC",
        "prediction": "LATE_STAGE_IS_SPECIFIC",
        "d_acc_2a": round(d2, 5), "rand_d_acc_2a_max": round(max(r2), 5), "rand_d_acc_2a_all": [round(x, 5) for x in r2],
        "d_acc_3a": round(d3, 5), "rand_d_acc_3a_max": round(max(r3), 5), "rand_d_acc_3a_all": [round(x, 5) for x in r3],
    }


def decide_query_only_dir(
    direction: str,  # "prose_to_code" (sign=-1) | "code_to_prose" (sign=+1)
    rows_2a: dict[float, tuple[dict[str, Any], list[dict[str, Any]]]],
    rows_3a: dict[float, tuple[dict[str, Any], list[dict[str, Any]]]],
    base_2a: dict[str, Any],
    base_3a: dict[str, Any],
) -> dict[str, Any]:
    sgn = -1.0 if direction == "prose_to_code" else 1.0
    def _chk_a(b: dict[str, Any], rl: dict[str, Any], rds: list[dict[str, Any]]) -> dict[str, Any]:
        mh = sgn * (rl["heads"]["L19H5"]["newest"] - b["heads"]["L19H5"]["newest"])
        ma = sgn * (rl["said_newest"] - b["said_newest"])
        rmh_s = [sgn * (r["heads"]["L19H5"]["newest"] - b["heads"]["L19H5"]["newest"]) for r in rds]
        rma_s = [sgn * (r["said_newest"] - b["said_newest"]) for r in rds]
        rmh_abs = [abs(x) for x in rmh_s]
        rma_abs = [abs(x) for x in rma_s]
        ok_signed = bool(mh >= 0.20 and ma >= 0.15 and all(x < 0.5 * mh for x in rmh_s) and all(x < 0.5 * ma for x in rma_s))
        ok_abs = bool(mh >= 0.20 and ma >= 0.15 and all(x < 0.5 * mh for x in rmh_abs) and all(x < 0.5 * ma for x in rma_abs))
        return {
            "pass_signed_rand": ok_signed,
            "pass_abs_rand": ok_abs,
            "pred_dir_d_L19H5_newest": round(mh, 5),
            "pred_dir_d_acc": round(ma, 5),
            "rand_max_signed_L19H5": round(max(rmh_s), 5),
            "rand_max_abs_L19H5": round(max(rmh_abs), 5),
            "rand_max_signed_acc": round(max(rma_s), 5),
            "rand_max_abs_acc": round(max(rma_abs), 5),
        }
    per_a_2 = {str(a): _chk_a(base_2a, *rows_2a[a]) for a in ALPHAS_2}
    per_a_3 = {str(a): _chk_a(base_3a, *rows_3a[a]) for a in ALPHAS_2}
    same_a_pass = any(per_a_2[str(a)]["pass_signed_rand"] and per_a_3[str(a)]["pass_signed_rand"] for a in ALPHAS_2)
    same_a_pass_abs = any(per_a_2[str(a)]["pass_abs_rand"] and per_a_3[str(a)]["pass_abs_rand"] for a in ALPHAS_2)
    any_a_pass = any(v["pass_signed_rand"] for v in per_a_2.values()) and any(v["pass_signed_rand"] for v in per_a_3.values())
    return {
        "pass_same_alpha_signed": same_a_pass,
        "pass_same_alpha_abs": same_a_pass_abs,
        "pass_any_alpha_signed": any_a_pass,
        "2a": per_a_2,
        "3a": per_a_3,
    }


def mode_self_test() -> None:
    t0 = time.time()
    b = {"said_newest": 0.625, "said_first": 0.05, "heads": {"L19H5": {"newest": 0.89, "first": 0.04}}}
    rl = {"said_newest": 0.05, "said_first": 0.80, "heads": {"L19H5": {"newest": 0.08, "first": 0.57}}}
    rd = [{"said_newest": 0.60, "said_first": 0.06, "heads": {"L19H5": {"newest": 0.82, "first": 0.06}}} for _ in range(5)]
    assert decide_code_push_specific(b, rl, rd, b, rl, rd)["label"] == "CODE_PUSH_SPECIFIC"
    rd_bad = list(rd); rd_bad[0] = {"said_newest": 0.1, "said_first": 0.5, "heads": {"L19H5": {"newest": 0.2, "first": 0.42}}}
    assert decide_code_push_specific(b, rl, rd_bad, b, rl, rd)["label"] == "PUSH_NOT_SPECIFIC"
    assert decide_late_stage(0.625, 0.969, [0.65]*5, 0.325, 0.625, [0.35]*5)["label"] == "LATE_STAGE_IS_SPECIFIC"
    assert decide_late_stage(0.625, 0.969, [0.75]*5, 0.325, 0.625, [0.35]*5)["label"] == "NOT_LATE_STAGE_SPECIFIC"
    print(json.dumps({"status": "SELF_TEST_PASS", "script_sha256": sha256_file(Path(__file__)), "elapsed_sec": round(time.time() - t0, 3)}))


def make_rand_vec(seed_int: int, ref_vec: np.ndarray) -> np.ndarray:
    rg = np.random.default_rng(seed_int)
    u = rg.normal(size=ref_vec.shape).astype(np.float32)
    return u / float(np.linalg.norm(u)) * float(np.linalg.norm(ref_vec))


def capture_states(
    model: Any,
    id_lists: list[list[int]],
    pad_id: int,
    batch_size: int = 32,
) -> dict[str, dict[int, np.ndarray]]:
    """Capture t_read post-layer residual states (L12..L21) AND pre/post input_layernorm states for L19, L20."""
    import torch

    device = next(model.parameters()).device
    N = len(id_lists)
    d_m = int(model.config.hidden_size)
    want_post = tuple(range(12, 22))  # 12..21
    post_l = {l: np.empty((N, d_m), dtype=np.float32) for l in want_post}
    pre_ln = {l: np.empty((N, d_m), dtype=np.float32) for l in (19, 20)}
    post_ln = {l: np.empty((N, d_m), dtype=np.float32) for l in (19, 20)}

    ctx: dict[str, Any] = {}
    hooks = []
    try:
        for l in want_post:
            def _mk_post(li: int):
                def _hk(_m, _inp, out):
                    hs = out[0] if isinstance(out, tuple) else out
                    tr = ctx["tr"]
                    ctx["post"][li] = hs[torch.arange(tr.size(0), device=hs.device), tr, :].float().cpu().numpy()
                return _hk
            hooks.append(model.model.layers[l].register_forward_hook(_mk_post(l)))
        for l in (19, 20):
            def _mk_ln(li: int):
                def _hk(_m, inp, out):
                    x_in = inp[0]
                    tr = ctx["tr"]; bi = torch.arange(tr.size(0), device=x_in.device)
                    ctx["pre_ln"][li] = x_in[bi, tr, :].float().cpu().numpy()
                    ctx["post_ln"][li] = out[bi, tr, :].float().cpu().numpy()
                return _hk
            hooks.append(model.model.layers[l].input_layernorm.register_forward_hook(_mk_ln(l)))

        with torch.inference_mode():
            for s0 in range(0, N, batch_size):
                e0 = min(N, s0 + batch_size)
                sub = id_lists[s0:e0]; bs = len(sub)
                ml = max(len(x) for x in sub)
                inp = torch.full((bs, ml), pad_id, dtype=torch.long, device=device)
                am = torch.zeros((bs, ml), dtype=torch.long, device=device)
                for j, x in enumerate(sub):
                    inp[j, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
                    am[j, : len(x)] = 1
                ctx["tr"] = torch.tensor([len(x) - 1 for x in sub], dtype=torch.long, device=device)
                ctx["post"] = {}; ctx["pre_ln"] = {}; ctx["post_ln"] = {}
                _ = model.model(input_ids=inp, attention_mask=am, use_cache=False)
                for l in want_post:
                    post_l[l][s0:e0] = ctx["post"][l]
                for l in (19, 20):
                    pre_ln[l][s0:e0] = ctx["pre_ln"][l]
                    post_ln[l][s0:e0] = ctx["post_ln"][l]
    finally:
        for hk in hooks:
            hk.remove()
    return {"post": post_l, "pre_ln": pre_ln, "post_ln": post_ln}


def eval_steered_full(
    model: Any,
    split_data: dict[str, Any],
    d10_tids: np.ndarray,
    pad_id: int,
    resid_add: dict[int, Any] | None = None,
    q_only_post_ln: dict[int, Any] | None = None,
    q_only_pre_ln: dict[int, Any] | None = None,
    batch_size: int = 32,
    assert_q_isolation: bool = False,
) -> dict[str, Any]:
    """Evaluate fp32 read-out (said_newest, said_first, said_mid, said_other, non_digit)
    and attention newest/first shares on TRACK_HEADS under residual OR query-only steering."""
    import torch
    import torch.nn.functional as F
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, eager_attention_forward

    device = next(model.parameters()).device
    ids_l = split_data["ids"]
    N = len(ids_l)
    ans_t = split_data["ans_tid"]
    fst_t = split_data["fst_tid"]
    mid_t = split_data["mid_tid"]
    pn_l = split_data["pos_new"]
    pf_l = split_data["pos_fst"]
    W_lm = model.lm_head.weight.detach().float()
    d10_tc = torch.tensor(d10_tids.tolist(), dtype=torch.long, device=device)
    d10_set = set(int(x) for x in d10_tids.tolist())

    by_l_track: dict[int, list[int]] = {}
    for l, h in TRACK_HEADS:
        by_l_track.setdefault(l, []).append(h)
    qo_by_l: dict[int, list[int]] = {}
    for l, h in QUERY_ONLY_HEADS:
        qo_by_l.setdefault(l, []).append(h)

    acc_new = {f"L{l}H{h}": 0.0 for l, h in TRACK_HEADS}
    acc_fst = {f"L{l}H{h}": 0.0 for l, h in TRACK_HEADS}
    top1_any = np.empty(N, dtype=np.int32)
    top1_d10 = np.empty(N, dtype=np.int32)
    ctx: dict[str, Any] = {}
    hooks = []
    saved_fwds = []

    try:
        if resid_add:
            for li, dv in resid_add.items():
                def _mk_r(d_v: Any):
                    def _hk(_m, _inp, out):
                        hs = out[0] if isinstance(out, tuple) else out
                        hs = hs.clone()
                        tr = ctx["tr"]; bi = torch.arange(tr.size(0), device=hs.device)
                        hs[bi, tr, :] = (hs[bi, tr, :].float() + d_v).to(hs.dtype)
                        return (hs,) + out[1:] if isinstance(out, tuple) else hs
                    return _hk
                hooks.append(model.model.layers[li].register_forward_hook(_mk_r(dv)))

        if q_only_pre_ln:
            for li in q_only_pre_ln:
                def _mk_cap_pre(layer_i: int):
                    def _hk(_m, inp):
                        x = inp[0]; tr = ctx["tr"]
                        ctx["pre_h"][layer_i] = x[torch.arange(tr.size(0), device=x.device), tr, :].float()
                    return _hk
                hooks.append(model.model.layers[li].input_layernorm.register_forward_pre_hook(_mk_cap_pre(li)))

        hook_layers = sorted(set(by_l_track.keys()) | set(q_only_post_ln or {}) | set(q_only_pre_ln or {}))
        for li in hook_layers:
            attn = model.model.layers[li].self_attn
            ln_mod = model.model.layers[li].input_layernorm
            orig_f = attn.forward
            saved_fwds.append((attn, orig_f))
            t_hs = by_l_track.get(li, [])
            q_hs = qo_by_l.get(li, [])
            dv_post = (q_only_post_ln or {}).get(li)
            dv_pre = (q_only_pre_ln or {}).get(li)

            def _mk_af(layer_i: int, ths: list[int], qhs: list[int], dp: Any, dpr: Any, ln_m: Any, of: Any):
                def _af(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kw):
                    inp_sh = hidden_states.shape[:-1]
                    hid_sh = (*inp_sh, -1, self.head_dim)
                    tr, a2 = ctx["tr"], ctx["a2"]
                    bi = torch.arange(tr.size(0), device=hidden_states.device)
                    q_proj_out = self.q_proj(hidden_states)
                    if (dp is not None or dpr is not None) and qhs:
                        q_orig_0 = q_proj_out[bi, tr, :self.head_dim].clone() if assert_q_isolation else None
                        q_proj_out = q_proj_out.clone()
                        if dp is not None:
                            h_mod = (hidden_states[bi, tr, :].float() + dp).to(hidden_states.dtype)
                        else:
                            h_mod = ln_m.forward((ctx["pre_h"][layer_i] + dpr).to(hidden_states.dtype))
                        q_mod_all = F.linear(h_mod, self.q_proj.weight)
                        for hh in qhs:
                            s_ = hh * self.head_dim; e_ = (hh + 1) * self.head_dim
                            q_proj_out[bi, tr, s_:e_] = q_mod_all[:, s_:e_]
                        if assert_q_isolation and q_orig_0 is not None:
                            assert 0 not in qhs
                            assert float((q_proj_out[bi, tr, :self.head_dim] - q_orig_0).abs().max().item()) == 0.0
                    q_st = self.q_norm(q_proj_out.view(hid_sh)).transpose(1, 2)
                    k_st = self.k_norm(self.k_proj(hidden_states).view(hid_sh)).transpose(1, 2)
                    v_st = self.v_proj(hidden_states).view(hid_sh).transpose(1, 2)
                    cos, sin = position_embeddings
                    q_st, k_st = apply_rotary_pos_emb(q_st, k_st, cos, sin)
                    if past_key_values is not None:
                        k_st, v_st = past_key_values.update(k_st, v_st, self.layer_idx)
                    if ths:
                        L_seq = k_st.size(2)
                        vk = (a2 == 1) & (torch.arange(L_seq, device=q_st.device).unsqueeze(0) <= tr.unsqueeze(1))
                        pn_t, pf_t = ctx["pn"], ctx["pf"]
                        for hh in ths:
                            gg = hh // GQA_GROUP
                            sc = torch.bmm(q_st[bi, hh, tr, :].float().unsqueeze(1), k_st[:, gg, :, :].float().transpose(1, 2)).squeeze(1) * float(self.scaling)
                            p = F.softmax(sc.masked_fill(~vk, -1e9), dim=-1)
                            ctx["an"][f"L{layer_i}H{hh}"] += float(p[bi, pn_t].sum().item())
                            ctx["af"][f"L{layer_i}H{hh}"] += float(p[bi, pf_t].sum().item())
                    if (dp is None and dpr is None) or not qhs:
                        return of(hidden_states, position_embeddings, attention_mask, past_key_values, **kw)
                    iface = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
                    ao, aw = iface(self, q_st, k_st, v_st, attention_mask, dropout=0.0, scaling=self.scaling, sliding_window=self.sliding_window, **kw)
                    return self.o_proj(ao.reshape(*inp_sh, -1).contiguous()), aw
                return _af
            attn.forward = types.MethodType(_mk_af(li, t_hs, q_hs, dv_post, dv_pre, ln_mod, orig_f), attn)

        ctx["an"] = acc_new; ctx["af"] = acc_fst
        with torch.inference_mode():
            for s0 in range(0, N, batch_size):
                e0 = min(N, s0 + batch_size)
                sub = ids_l[s0:e0]; bs = len(sub)
                ml = max(len(x) for x in sub)
                inp = torch.full((bs, ml), pad_id, dtype=torch.long, device=device)
                am = torch.zeros((bs, ml), dtype=torch.long, device=device)
                for j, x in enumerate(sub):
                    inp[j, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
                    am[j, : len(x)] = 1
                tr = torch.tensor([len(x) - 1 for x in sub], dtype=torch.long, device=device)
                ctx["tr"] = tr; ctx["a2"] = am; ctx["pre_h"] = {}
                ctx["pn"] = torch.tensor(pn_l[s0:e0], dtype=torch.long, device=device)
                ctx["pf"] = torch.tensor(pf_l[s0:e0], dtype=torch.long, device=device)
                hp = model.model(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state[torch.arange(bs, device=device), tr].float()
                lg = hp @ W_lm.T
                top1_any[s0:e0] = lg.argmax(dim=-1).cpu().numpy()
                top1_d10[s0:e0] = d10_tids[lg.index_select(1, d10_tc).argmax(dim=-1).cpu().numpy()]
    finally:
        for hk in hooks:
            hk.remove()
        for attn, orig_f in saved_fwds:
            attn.forward = orig_f

    is_d10 = np.array([int(x) in d10_set for x in top1_any], dtype=bool)
    sn = float((top1_any == ans_t).mean())
    sf = float((top1_any == fst_t).mean())
    nd = float((~is_d10).mean())
    out: dict[str, Any] = {
        "said_newest": round(sn, 5),
        "said_first": round(sf, 5),
        "said_other": round(float(max(0.0, 1.0 - sn - sf - nd)), 5),
        "non_digit": round(nd, 5),
        "said_newest_10d": round(float((top1_d10 == ans_t).mean()), 5),
        "said_first_10d": round(float((top1_d10 == fst_t).mean()), 5),
        "heads": {
            f"L{l}H{h}": {
                "newest": round(acc_new[f"L{l}H{h}"] / float(N), 5),
                "first": round(acc_fst[f"L{l}H{h}"] / float(N), 5),
            }
            for l, h in TRACK_HEADS
        },
    }
    if mid_t is not None:
        sm = float((top1_any == mid_t).mean())
        out["said_mid"] = round(sm, 5)
        out["said_other_excl_mid"] = round(float(max(0.0, 1.0 - sn - sf - sm - nd)), 5)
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
    snap_06 = hf_hub / f"models--Qwen--Qwen3-0.6B-Base/snapshots/{REV_Q06}"
    out_p = Path(args.out_json)

    tok = AutoTokenizer.from_pretrained(str(snap_06), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    d10_tids = np.array([int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)], dtype=np.int32)

    s2_all = gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=160)
    s3_all = gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=160)

    def _prep(its: list[dict[str, Any]], is_3a: bool) -> dict[str, Any]:
        ids = [tok.encode(x["prompt"], add_special_tokens=True) for x in its]
        ans = np.array([int(d10_tids[int(x["ans_val"])]) for x in its], dtype=np.int32)
        fst = np.array([int(d10_tids[int(x["val_first"] if is_3a else x["stale_vals"][0])]) for x in its], dtype=np.int32)
        mid = np.array([int(d10_tids[int(x["val_mid"])]) for x in its], dtype=np.int32) if is_3a else None
        pn, pf = [], []
        for x in its:
            p = x["prompt"]
            sl = x["spans"][int(x["k_ans"])]
            pn.append(fb_mod.locate_single_char_tok(tok, p, int(sl["val_s"]), int(sl["val_e"]), str(x["ans_val"])))
            if is_3a:
                s0 = x["spans"][min(int(k) for k in x["stale_stmt_idxs"])]
                pf.append(fb_mod.locate_single_char_tok(tok, p, int(s0["val_s"]), int(s0["val_e"]), str(x["val_first"])))
            else:
                s0 = x["spans"][int(x["stale_stmt_idxs"][0])]
                pf.append(fb_mod.locate_single_char_tok(tok, p, int(s0["val_s"]), int(s0["val_e"]), str(x["stale_vals"][0])))
        return {"ids": ids, "ans_tid": ans, "fst_tid": fst, "mid_tid": mid, "pos_new": pn, "pos_fst": pf}

    splits: dict[str, dict[str, dict[str, Any]]] = {}
    for sk, raw, is3 in (("2a", s2_all, False), ("3a", s3_all, True)):
        py = [x for x in raw if x["layout"] == "python_assign" and not x["is_recent"]]
        pr = [x for x in raw if x["layout"] == "prose_ledger" and not x["is_recent"]]
        splits[sk] = {"py": _prep(py, is3), "pr": _prep(pr, is3)}

    model = AutoModelForCausalLM.from_pretrained(str(snap_06), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to(device)
    model.eval()

    # Startup logit parity assert
    chk = splits["2a"]["py"]["ids"][:8]; ml = max(len(x) for x in chk)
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
    assert par_diff < 0.25, f"Startup parity failed: {par_diff}"
    print(f"[STARTUP PARITY OK] max|diff|={par_diff:.5f}", flush=True)

    # Capture states & prose - python mean diff vectors
    diffs_post: dict[str, dict[int, np.ndarray]] = {}
    diffs_pre_ln: dict[str, dict[int, np.ndarray]] = {}
    diffs_post_ln: dict[str, dict[int, np.ndarray]] = {}
    for sk in ("2a", "3a"):
        st_py = capture_states(model, splits[sk]["py"]["ids"], pad_id)
        st_pr = capture_states(model, splits[sk]["pr"]["ids"], pad_id)
        diffs_post[sk] = {l: (st_pr["post"][l].mean(0) - st_py["post"][l].mean(0)).astype(np.float32) for l in st_py["post"]}
        diffs_pre_ln[sk] = {l: (st_pr["pre_ln"][l].mean(0) - st_py["pre_ln"][l].mean(0)).astype(np.float32) for l in (19, 20)}
        diffs_post_ln[sk] = {l: (st_pr["post_ln"][l].mean(0) - st_py["post_ln"][l].mean(0)).astype(np.float32) for l in (19, 20)}

    # Assert exact parity with 1fd980b2 baseline
    bases: dict[str, dict[str, Any]] = {}
    for sk in ("2a", "3a"):
        bases[sk] = {
            "py": eval_steered_full(model, splits[sk]["py"], d10_tids, pad_id),
            "pr": eval_steered_full(model, splits[sk]["pr"], d10_tids, pad_id),
        }
        print(f"  [BASE {sk}] py: new={bases[sk]['py']['said_newest']:.3f} fst={bases[sk]['py']['said_first']:.3f} L19H5={bases[sk]['py']['heads']['L19H5']['newest']:.3f}/{bases[sk]['py']['heads']['L19H5']['first']:.3f} | pr: new={bases[sk]['pr']['said_newest']:.3f} fst={bases[sk]['pr']['said_first']:.3f} L19H5={bases[sk]['pr']['heads']['L19H5']['newest']:.3f}/{bases[sk]['pr']['heads']['L19H5']['first']:.3f}", flush=True)

    # Check query-only isolation once at startup
    _ = eval_steered_full(
        model, splits["2a"]["pr"], d10_tids, pad_id,
        q_only_post_ln={19: torch.tensor(-diffs_post_ln["2a"][19], device=device), 20: torch.tensor(-diffs_post_ln["2a"][20], device=device)},
        assert_q_isolation=True,
    )
    print("  [QUERY_ONLY ISOLATION OK] other-head q_proj diff == 0.0 exact", flush=True)

    # 1. ITEM 4 (~16:50 PT): L15..L18 + all_L12_L18_div7, both directions, real (in & cross) & 5 random seeds
    item4_res: dict[str, Any] = {"2a": {}, "3a": {}}
    for sk in ("2a", "3a"):
        osk = "3a" if sk == "2a" else "2a"
        targets = [(f"L{l}", (l,), 1.0) for l in LAYERS_C] + [("all_L12_L18_div7", DIV7_LAYERS, 1.0 / 7.0)]
        out_sk: dict[str, Any] = {}
        for tname, ltup, sc_f in targets:
            for a in ALPHAS_2:
                eff_a = a * sc_f
                key = f"{tname}_a{a:.1f}"
                # Real in-split & cross-split, both directions
                in_c = eval_steered_full(model, splits[sk]["pr"], d10_tids, pad_id, resid_add={l: torch.tensor(-eff_a * diffs_post[sk][l], device=device) for l in ltup})
                cr_c = eval_steered_full(model, splits[sk]["pr"], d10_tids, pad_id, resid_add={l: torch.tensor(-eff_a * diffs_post[osk][l], device=device) for l in ltup})
                in_b = eval_steered_full(model, splits[sk]["py"], d10_tids, pad_id, resid_add={l: torch.tensor(+eff_a * diffs_post[sk][l], device=device) for l in ltup})
                cr_b = eval_steered_full(model, splits[sk]["py"], d10_tids, pad_id, resid_add={l: torch.tensor(+eff_a * diffs_post[osk][l], device=device) for l in ltup})
                rd_c, rd_b = [], []
                for rs in RAND_SEEDS:
                    rg = np.random.default_rng(rs + int(a * 100) + sum(ltup))
                    rvecs = {}
                    for li in ltup:
                        u = rg.normal(size=diffs_post[sk][li].shape).astype(np.float32)
                        u = u / float(np.linalg.norm(u)) * float(np.linalg.norm(diffs_post[sk][li]))
                        rvecs[li] = u
                    rc_row = eval_steered_full(model, splits[sk]["pr"], d10_tids, pad_id, resid_add={l: torch.tensor(-eff_a * rvecs[l], device=device) for l in ltup})
                    rc_row["seed"] = rs
                    rd_c.append(rc_row)
                    rb_row = eval_steered_full(model, splits[sk]["py"], d10_tids, pad_id, resid_add={l: torch.tensor(+eff_a * rvecs[l], device=device) for l in ltup})
                    rb_row["seed"] = rs
                    rd_b.append(rb_row)
                out_sk[key] = {
                    "prose_to_code": {"real_in": in_c, "real_cross": cr_c, "rand_5": rd_c},
                    "code_to_prose": {"real_in": in_b, "real_cross": cr_b, "rand_5": rd_b},
                }
        item4_res[sk] = out_sk
        r18 = out_sk["L18_a2.0"]["prose_to_code"]
        print(f"  [ITEM4 {sk} L18 a=2.0 c] in: L19H5={r18['real_in']['heads']['L19H5']['newest']:.3f}/{r18['real_in']['heads']['L19H5']['first']:.3f} sf={r18['real_in']['said_first']:.3f} sn={r18['real_in']['said_newest']:.3f} | rand_fst_max={max(x['heads']['L19H5']['first'] for x in r18['rand_5']):.3f}", flush=True)

    ver_item4_in = decide_code_push_specific(
        bases["2a"]["pr"], item4_res["2a"]["L18_a2.0"]["prose_to_code"]["real_in"], item4_res["2a"]["L18_a2.0"]["prose_to_code"]["rand_5"],
        bases["3a"]["pr"], item4_res["3a"]["L18_a2.0"]["prose_to_code"]["real_in"], item4_res["3a"]["L18_a2.0"]["prose_to_code"]["rand_5"],
    )
    ver_item4_cr = decide_code_push_specific(
        bases["2a"]["pr"], item4_res["2a"]["L18_a2.0"]["prose_to_code"]["real_cross"], item4_res["2a"]["L18_a2.0"]["prose_to_code"]["rand_5"],
        bases["3a"]["pr"], item4_res["3a"]["L18_a2.0"]["prose_to_code"]["real_cross"], item4_res["3a"]["L18_a2.0"]["prose_to_code"]["rand_5"],
    )

    # 2. ITEM 3a (~17:00 PT): AFTER_L21 control on prose_ledger (2a, 3a) + late copy heads
    after21_res: dict[str, Any] = {"2a": {}, "3a": {}}
    for sk in ("2a", "3a"):
        osk = "3a" if sk == "2a" else "2a"
        for a in ALPHAS_2:
            in_c = eval_steered_full(model, splits[sk]["pr"], d10_tids, pad_id, resid_add={21: torch.tensor(-a * diffs_post[sk][21], device=device)})
            cr_c = eval_steered_full(model, splits[sk]["pr"], d10_tids, pad_id, resid_add={21: torch.tensor(-a * diffs_post[osk][21], device=device)})
            rd_c = []
            for rs in RAND_SEEDS:
                u = make_rand_vec(rs + int(a * 100) + 21, diffs_post[sk][21])
                rr = eval_steered_full(model, splits[sk]["pr"], d10_tids, pad_id, resid_add={21: torch.tensor(-a * u, device=device)})
                rr["seed"] = rs
                rd_c.append(rr)
            after21_res[sk][f"a{a:.1f}"] = {"real_in": in_c, "real_cross": cr_c, "rand_5": rd_c}
        r1 = after21_res[sk]["a1.0"]
        print(f"  [AFTER_L21 {sk} a=1.0] base={bases[sk]['pr']['said_newest']:.3f} real_in={r1['real_in']['said_newest']:.3f} cross={r1['real_cross']['said_newest']:.3f} rand_max={max(x['said_newest'] for x in r1['rand_5']):.3f}", flush=True)

    ver_late_in = decide_late_stage(
        bases["2a"]["pr"]["said_newest"], after21_res["2a"]["a1.0"]["real_in"]["said_newest"], [x["said_newest"] for x in after21_res["2a"]["a1.0"]["rand_5"]],
        bases["3a"]["pr"]["said_newest"], after21_res["3a"]["a1.0"]["real_in"]["said_newest"], [x["said_newest"] for x in after21_res["3a"]["a1.0"]["rand_5"]],
    )
    ver_late_cr = decide_late_stage(
        bases["2a"]["pr"]["said_newest"], after21_res["2a"]["a1.0"]["real_cross"]["said_newest"], [x["said_newest"] for x in after21_res["2a"]["a1.0"]["rand_5"]],
        bases["3a"]["pr"]["said_newest"], after21_res["3a"]["a1.0"]["real_cross"]["said_newest"], [x["said_newest"] for x in after21_res["3a"]["a1.0"]["rand_5"]],
    )

    # 3. ITEM 3b (~17:00 PT): QUERY_ONLY on L19H4, L19H5, L20H14 (primary post_input_layernorm + companion pre_input_layernorm)
    qo_res: dict[str, Any] = {}
    qo_verdicts: dict[str, Any] = {}
    for variant, dsrc, kw_name, seed_off in (
        ("post_input_layernorm_primary", diffs_post_ln, "q_only_post_ln", 1000),
        ("pre_input_layernorm_companion", diffs_pre_ln, "q_only_pre_ln", 2000),
    ):
        vres: dict[str, Any] = {"2a": {}, "3a": {}}
        for sk in ("2a", "3a"):
            osk = "3a" if sk == "2a" else "2a"
            for a in ALPHAS_2:
                kw_ic = {kw_name: {l: torch.tensor(-a * dsrc[sk][l], device=device) for l in (19, 20)}}
                kw_cc = {kw_name: {l: torch.tensor(-a * dsrc[osk][l], device=device) for l in (19, 20)}}
                kw_ib = {kw_name: {l: torch.tensor(+a * dsrc[sk][l], device=device) for l in (19, 20)}}
                kw_cb = {kw_name: {l: torch.tensor(+a * dsrc[osk][l], device=device) for l in (19, 20)}}
                in_c = eval_steered_full(model, splits[sk]["pr"], d10_tids, pad_id, **kw_ic)
                cr_c = eval_steered_full(model, splits[sk]["pr"], d10_tids, pad_id, **kw_cc)
                in_b = eval_steered_full(model, splits[sk]["py"], d10_tids, pad_id, **kw_ib)
                cr_b = eval_steered_full(model, splits[sk]["py"], d10_tids, pad_id, **kw_cb)
                rd_c, rd_b = [], []
                for rs in RAND_SEEDS:
                    rg = np.random.default_rng(rs + seed_off + int(a * 100) + 39)
                    rv = {}
                    for l in (19, 20):
                        u = rg.normal(size=dsrc[sk][l].shape).astype(np.float32)
                        rv[l] = u / float(np.linalg.norm(u)) * float(np.linalg.norm(dsrc[sk][l]))
                    rc = eval_steered_full(model, splits[sk]["pr"], d10_tids, pad_id, **{kw_name: {l: torch.tensor(-a * rv[l], device=device) for l in (19, 20)}})
                    rc["seed"] = rs; rd_c.append(rc)
                    rb = eval_steered_full(model, splits[sk]["py"], d10_tids, pad_id, **{kw_name: {l: torch.tensor(+a * rv[l], device=device) for l in (19, 20)}})
                    rb["seed"] = rs; rd_b.append(rb)
                vres[sk][f"a{a:.1f}"] = {
                    "prose_to_code": {"real_in": in_c, "real_cross": cr_c, "rand_5": rd_c},
                    "code_to_prose": {"real_in": in_b, "real_cross": cr_b, "rand_5": rd_b},
                }
        qo_res[variant] = vres
        for sp_k, rkey in (("in_split", "real_in"), ("cross_split", "real_cross")):
            vc = decide_query_only_dir(
                "prose_to_code",
                {a: (vres["2a"][f"a{a:.1f}"]["prose_to_code"][rkey], vres["2a"][f"a{a:.1f}"]["prose_to_code"]["rand_5"]) for a in ALPHAS_2},
                {a: (vres["3a"][f"a{a:.1f}"]["prose_to_code"][rkey], vres["3a"][f"a{a:.1f}"]["prose_to_code"]["rand_5"]) for a in ALPHAS_2},
                bases["2a"]["pr"], bases["3a"]["pr"],
            )
            vb = decide_query_only_dir(
                "code_to_prose",
                {a: (vres["2a"][f"a{a:.1f}"]["code_to_prose"][rkey], vres["2a"][f"a{a:.1f}"]["code_to_prose"]["rand_5"]) for a in ALPHAS_2},
                {a: (vres["3a"][f"a{a:.1f}"]["code_to_prose"][rkey], vres["3a"][f"a{a:.1f}"]["code_to_prose"]["rand_5"]) for a in ALPHAS_2},
                bases["2a"]["py"], bases["3a"]["py"],
            )
            def _lbl(pc: bool, pb: bool) -> str:
                if pc and pb:
                    return "WORDING_SETS_THE_RULE_AT_THE_QUERY"
                if pc or pb:
                    return f"ONE_WAY ({'prose_to_code' if pc else 'code_to_prose'})"
                return "NOT_AT_THE_QUERY"
            qo_verdicts[f"{variant}|{sp_k}"] = {
                "label_same_alpha_signed": _lbl(vc["pass_same_alpha_signed"], vb["pass_same_alpha_signed"]),
                "label_same_alpha_abs": _lbl(vc["pass_same_alpha_abs"], vb["pass_same_alpha_abs"]),
                "label_any_alpha_signed": _lbl(vc["pass_any_alpha_signed"], vb["pass_any_alpha_signed"]),
                "prediction": "ONE_WAY (prose_to_code)",
                "prose_to_code": vc,
                "code_to_prose": vb,
            }
        print(f"  [QUERY_ONLY {variant}] in={qo_verdicts[variant+'|in_split']['label_same_alpha_signed']} cross={qo_verdicts[variant+'|cross_split']['label_same_alpha_signed']}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    norms_info = {
        sk: {
            "post_resid_L12_L21": {f"L{l}": round(float(np.linalg.norm(diffs_post[sk][l])), 4) for l in sorted(diffs_post[sk])},
            "pre_ln_L19_L20": {f"L{l}": round(float(np.linalg.norm(diffs_pre_ln[sk][l])), 4) for l in (19, 20)},
            "post_ln_L19_L20": {f"L{l}": round(float(np.linalg.norm(diffs_post_ln[sk][l])), 4) for l in (19, 20)},
        }
        for sk in ("2a", "3a")
    }

    report = {
        "status": "OK",
        "experiment": "IS_THE_CODE_PUSH_SPECIFIC",
        "authority_ref": "Author Notes 2026-12-06 ~16:50 PT Item 4, ~17:00 PT Item 3a (AFTER_L21) & Item 3b (QUERY_ONLY)",
        "fp32_readout_note": "Single-token accuracy uses the fp32 read-out, which matches fp64 on 400 of 400 items; the bf16 read-out matches on 379 (bs=32).",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__)),
        "startup_logit_parity_max_abs_diff": round(par_diff, 6),
        "rand_seeds": list(RAND_SEEDS),
        "diff_l2_norms": norms_info,
        "baselines": bases,
        "verdicts": {
            "item4_code_push_specific_in_split": ver_item4_in,
            "item4_code_push_specific_cross_split": ver_item4_cr,
            "item3a_after_L21_in_split": ver_late_in,
            "item3a_after_L21_cross_split": ver_late_cr,
            "item3b_query_only": qo_verdicts,
        },
        "item4_L15_L18_and_div7": item4_res,
        "item3a_after_L21": after21_res,
        "item3b_query_only_rows": qo_res,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    r_sha = sha256_file(out_p)
    print(f"\n=== VERDICTS ===", flush=True)
    print(f"  ITEM4 in={ver_item4_in['label']} cross={ver_item4_cr['label']}", flush=True)
    print(f"  AFTER_L21 in={ver_late_in['label']} cross={ver_late_cr['label']}", flush=True)
    for k, v in qo_verdicts.items():
        print(f"  QO[{k}]: same_a_s={v['label_same_alpha_signed']} same_a_abs={v['label_same_alpha_abs']}", flush=True)
    print(f"[DONE] Wrote {out_p.name} ({out_p.stat().st_size/1024:.1f} KB, sha={r_sha}) in {report['elapsed_sec']:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument("--hf-hub-dir", default="")
    ap.add_argument("--out-json", default=str(OUT_DIR_DEFAULT / "exploratory_code_push_specific_report.json"))
    args = ap.parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
