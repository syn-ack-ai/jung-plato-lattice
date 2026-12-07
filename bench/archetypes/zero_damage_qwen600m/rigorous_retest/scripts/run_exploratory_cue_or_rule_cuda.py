#!/usr/bin/env python3
"""CUE OR RULE (Author Note 2026-12-06 ~16:50 PT Item 5).

9 x 500-step trainings (3 seeds 101..103 each) on Qwen3-0.6B-Base, exact Part 1 S2g recipe:
  1. S2g_NC      : {L19H4, L19H5} (393,216 = 0.066%), TASK CE, lr=3e-4, 5f5641d5 mix with
                   strip_scope_comment_py applied to EVERY scope training item.
  2. S2g_MIXLOSS : {L19H4, L19H5} (393,216 = 0.066%), lr=1e-4 (matching Part 1 S2g_AIM & Part 2 R3;
                   Part 1 pure CE uses 3e-4, AIM uses 1e-4), original 5f5641d5 mix; uniform per-item
                   batch mean of fp32 AIM NLL (mean over L19H4, L19H5) on look-up+scope items
                   (6,000/8,000) and fp32 answer CE on compute_inc items (2,000/8,000),
                   + lambda_kl=1.0 top-32 KL vs untouched ref.
  3. CTRL_S2g_NC : {L19H0, L19H1} (393,216 = 0.066%), TASK CE, lr=3e-4, same S2g_NC mix.

Single-token accuracy uses fp32 read-out (matches fp64 on 400/400 items; bf16 matches 379).
Zero prompt/completion/code text stored in JSON.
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
OUT_DIR_DEFAULT = SCRIPT_DIR.parent / "v4_reasoning_unlock"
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
EXPECTED_BASE_MIX_SHA = "5f5641d5a10877c6150b9b6de07faec3ff51109da172980eb8ea5b557ff8c0c0"
SEEDS_3 = (101, 102, 103)
FULL_STEPS = 500
FULL_WARMUP = 30
LR_TASK = 3e-4
LR_MIXLOSS = 1e-4

S2_HEADS: tuple[tuple[int, int], ...] = ((19, 4), (19, 5))
CTRL_S2_HEADS: tuple[tuple[int, int], ...] = ((19, 0), (19, 1))

HEAD_GROUPS = {
    "S2g_NC": S2_HEADS,
    "S2g_MIXLOSS": S2_HEADS,
    "CTRL_S2g_NC": CTRL_S2_HEADS,
}
ARM_SPECS = [
    ("S2g_NC", "NC_CE", LR_TASK),
    ("S2g_MIXLOSS", "MIXLOSS", LR_MIXLOSS),
    ("CTRL_S2g_NC", "NC_CE", LR_TASK),
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def decide_s2g_nc(v1_nc: float, v2_nc: float, v1_c: float, v2_c: float, lk2: float, cinc_a3: float) -> dict[str, Any]:
    if v1_nc >= 0.90 and v2_nc >= 0.90 and v1_c >= 0.90 and v2_c >= 0.90 and lk2 >= 0.90 and cinc_a3 >= 0.90:
        lbl = "CUE_NOT_NEEDED"
    elif v1_nc < 0.60:
        lbl = "RULE_NEEDS_THE_CUE"
    else:
        lbl = "MIXED"
    return {
        "label": lbl, "prediction": "CUE_NOT_NEEDED",
        "v1_nc": round(v1_nc, 5), "v2_nc": round(v2_nc, 5),
        "v1_cmt": round(v1_c, 5), "v2_cmt": round(v2_c, 5),
        "lk2_fresh": round(lk2, 5), "cinc_A3_any": round(cinc_a3, 5),
    }


def decide_s2g_mixloss(v1_nc: float, cinc_a3: float, lk2: float) -> dict[str, Any]:
    ok = bool(v1_nc >= 0.70 and cinc_a3 >= 0.90 and lk2 >= 0.85)
    return {
        "label": "BEST_OF_BOTH" if ok else "NOT_BEST_OF_BOTH",
        "prediction": "BEST_OF_BOTH",
        "v1_nc": round(v1_nc, 5), "cinc_A3_any": round(cinc_a3, 5), "lk2_fresh": round(lk2, 5),
    }


def build_nc_mix_from_base(
    tok: Any,
    base_items: list[dict[str, Any]],
    excl_prompts: set[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    excl_all = set(excl_prompts) | {p1_mod.strip_scope_comment_py(p) for p in excl_prompts}
    nc_items: list[dict[str, Any]] = []
    nc_prompts: list[str] = []
    n_py_changed = 0
    n_pr_changed = 0
    for it in base_items:
        p = tok.decode(it["input_ids"], skip_special_tokens=False)
        gt = it["group_tag"]
        if gt.startswith("scope_"):
            p_s = p1_mod.strip_scope_comment_py(p)
            if p_s != p:
                if gt.endswith("_A"):
                    n_py_changed += 1
                else:
                    n_pr_changed += 1
            assert not any(ln.lstrip().startswith("#") for ln in p_s.split("\n"))
            ids_s = tok.encode(p_s, add_special_tokens=False)
            assert tok.decode(ids_s, skip_special_tokens=False) == p_s
            rec = dict(it)
            rec["input_ids"] = ids_s
            rec["t_read"] = len(ids_s) - 1
            nc_items.append(rec)
            nc_prompts.append(p_s)
        else:
            nc_items.append(dict(it))
            nc_prompts.append(p)
    assert n_pr_changed == 0, f"Prose scope changed: {n_pr_changed}"
    assert n_py_changed == 1000, f"Expected 1000 Python scope stripped, got {n_py_changed}"
    n_dup = len(nc_prompts) - len(set(nc_prompts))
    n_ov = len(set(nc_prompts) & excl_all)
    assert n_dup == 0, f"Stripping created {n_dup} duplicate train prompts!"
    assert n_ov == 0, f"Stripping created {n_ov} overlaps with eval!"
    nc_sha = gc_mod.prompts_sha256(nc_prompts)
    return nc_items, {
        "source_mix_sha256": EXPECTED_BASE_MIX_SHA,
        "mix_prompts_sha256_nc": nc_sha,
        "n_total": len(nc_items),
        "n_scope_py_stripped": n_py_changed,
        "n_scope_prose_changed": n_pr_changed,
        "n_internal_dups": n_dup,
        "n_eval_overlap_cmt_and_stripped": n_ov,
    }


@contextmanager
def sparse_qk_mixloss_patch(model: Any, heads: tuple[tuple[int, int], ...], device: Any):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, eager_attention_forward

    spec = rt_mod.head_kv_spec(heads)
    q_by_l = {int(k): list(v) for k, v in spec["q_by_layer"].items()}
    kv_by_l = {int(k): list(v) for k, v in spec["kv_by_layer"].items()}
    target_layers = sorted(q_by_l.keys())
    hd = rt_mod.HEAD_DIM; dm = rt_mod.D_MODEL; gqa = rt_mod.GQA_GROUP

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
        "active": False, "t_read": None, "att_2d": None, "pos_tgt": None,
        "per_item_nll": [], "check_bf16": False, "prob_vals": {}, "prob_vals_bf16": {},
    }
    saved = []
    try:
        for li in target_layers:
            attn = model.model.layers[li].self_attn
            saved.append((attn, attn.forward))
            qhs, kvs = q_by_l[li], kv_by_l[li]

            def _mk(layer_i: int, qhl: list[int], kvl: list[int]):
                def _fwd(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kw):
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
                    if ctx["active"]:
                        tr, a2, pp = ctx["t_read"], ctx["att_2d"], ctx["pos_tgt"]
                        bi = torch.arange(tr.size(0), device=q_st.device)
                        L_seq = k_st.size(2)
                        vk = (a2 == 1) & (torch.arange(L_seq, device=q_st.device).unsqueeze(0) <= tr.unsqueeze(1))
                        for hh in qhl:
                            gg = hh // gqa
                            sc = torch.bmm(q_st[bi, hh, tr, :].float().unsqueeze(1), k_st[:, gg, :, :].float().transpose(1, 2)).squeeze(1) * float(self.scaling)
                            lp = F.log_softmax(sc.masked_fill(~vk, -1e9), dim=-1)
                            ctx["per_item_nll"].append(-lp[bi, pp])
                            if ctx["check_bf16"]:
                                ctx["prob_vals"][f"L{layer_i}H{hh}"] = lp.detach().exp()
                                sc16 = (torch.bmm(q_st[bi, hh, tr, :].unsqueeze(1), k_st[:, gg, :, :].transpose(1, 2)).squeeze(1) * self.scaling).float()
                                ctx["prob_vals_bf16"][f"L{layer_i}H{hh}"] = F.softmax(sc16.masked_fill(~vk, -1e9), dim=-1).to(dt).float().detach()
                    iface = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
                    ao, aw = iface(self, q_st, k_st, v_st, attention_mask, dropout=0.0 if self.training else self.attention_dropout, scaling=self.scaling, sliding_window=self.sliding_window, **kw)
                    return self.o_proj(ao.reshape(*inp_sh, -1).contiguous()), aw
                return _fwd
            attn.forward = types.MethodType(_mk(li, qhs, kvs), attn)
        yield {"params": all_params, "dq": dq_params, "dk": dk_params, "ctx": ctx, "spec": spec}
    finally:
        for attn, orig_f in saved:
            attn.forward = orig_f


def train_arm(
    stu: Any, ref: Any, base_sd_cpu: dict[str, Any], mode_kind: str,
    train_items: list[dict[str, Any]], pack: dict[str, Any], pad_id: int, device: Any,
    heads: tuple[tuple[int, int], ...], lr: float, seed: int, delta_path: Path,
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
    kl_pool = pack["train_local"]
    kl_perm = rng.permutation(len(kl_pool)); kl_ptr = 0
    par_err: Any = None
    t0 = time.time()
    last_m: dict[str, Any] = {}

    with sparse_qk_mixloss_patch(stu, heads, device) as sp:
        if mode_kind == "MIXLOSS" and verify_parity:
            sub_c = [train_items[i] for i in (0, 2000, 4000, 6000)]
            ml_c = max(len(x["input_ids"]) for x in sub_c)
            ic = torch.full((4, ml_c), pad_id, dtype=torch.long, device=device)
            ac = torch.zeros((4, ml_c), dtype=torch.long, device=device)
            for j, x in enumerate(sub_c):
                ic[j, : len(x["input_ids"])] = torch.tensor(x["input_ids"], dtype=torch.long, device=device)
                ac[j, : len(x["input_ids"])] = 1
            tr_c = torch.tensor([x["t_read"] for x in sub_c], dtype=torch.long, device=device)
            pp_c = torch.tensor([x["pos_aim_one"] for x in sub_c], dtype=torch.long, device=device)
            stu.config._attn_implementation = "eager"
            sp["ctx"]["active"] = True; sp["ctx"]["check_bf16"] = True
            sp["ctx"]["t_read"] = tr_c; sp["ctx"]["att_2d"] = ac; sp["ctx"]["pos_tgt"] = pp_c
            sp["ctx"]["per_item_nll"] = []; sp["ctx"]["prob_vals"] = {}; sp["ctx"]["prob_vals_bf16"] = {}
            with torch.inference_mode():
                oe = stu(input_ids=ic, attention_mask=ac, output_attentions=True, use_cache=False)
            bi = torch.arange(4, device=device)
            md = md_mean = md_bf16 = 0.0
            for li, hh in sorted(set(heads)):
                ep = oe.attentions[li][bi, hh, tr_c, :].float()
                df = (ep - sp["ctx"]["prob_vals"][f"L{li}H{hh}"]).abs()
                md = max(md, float(df.max().item()))
                md_mean = max(md_mean, float(df.mean().item()))
                md_bf16 = max(md_bf16, float((ep - sp["ctx"]["prob_vals_bf16"][f"L{li}H{hh}"]).abs().max().item()))
            sp["ctx"]["active"] = False; sp["ctx"]["check_bf16"] = False
            sp["ctx"]["per_item_nll"] = []; sp["ctx"]["prob_vals"] = {}; sp["ctx"]["prob_vals_bf16"] = {}
            del oe
            stu.config._attn_implementation = "sdpa"
            assert md_bf16 < 1e-4 and md_mean < 5e-3 and md < 5e-2, f"MIXLOSS parity: bf16={md_bf16} mean={md_mean} max={md}"
            par_err = {"bf16_exact_max": round(md_bf16, 6), "fp32_mean": round(md_mean, 6), "fp32_max": round(md, 6)}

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
            s_aim = s_ce = s_kl = 0.0
            n_aim_tot = n_ce_tot = 0
            for _ga in range(rt_mod.GRAD_ACCUM):
                if lk_ptr + rt_mod.LOOKUP_MB > n_tr:
                    lk_perm = rng.permutation(n_tr); lk_ptr = 0
                b_idx = lk_perm[lk_ptr : lk_ptr + rt_mod.LOOKUP_MB].tolist(); lk_ptr += rt_mod.LOOKUP_MB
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

                if mode_kind == "NC_CE":
                    lg = stu(input_ids=inp_l, attention_mask=att_l, use_cache=False).logits
                    l_ce = F.cross_entropy(lg[bi, tr_t, :].float(), ans_t)
                    s_ce += float(l_ce.item()) / rt_mod.GRAD_ACCUM
                    del lg
                    (l_ce / float(rt_mod.GRAD_ACCUM)).backward()
                    del l_ce
                else:
                    is_cinc = torch.tensor([train_items[g]["group_tag"].startswith("cinc_") for g in b_idx], dtype=torch.bool, device=device)
                    pp_t = torch.tensor([train_items[g]["pos_aim_one"] for g in b_idx], dtype=torch.long, device=device)
                    sp["ctx"]["active"] = True; sp["ctx"]["check_bf16"] = False
                    sp["ctx"]["t_read"] = tr_t; sp["ctx"]["att_2d"] = att_l; sp["ctx"]["pos_tgt"] = pp_t
                    sp["ctx"]["per_item_nll"] = []
                    lg = stu(input_ids=inp_l, attention_mask=att_l, use_cache=False).logits
                    aim_vec = torch.stack(sp["ctx"]["per_item_nll"], dim=0).mean(dim=0)
                    sp["ctx"]["active"] = False; sp["ctx"]["per_item_nll"] = []
                    ce_vec = F.cross_entropy(lg[bi, tr_t, :].float(), ans_t, reduction="none")
                    del lg
                    l_mix = torch.where(is_cinc, ce_vec, aim_vec).mean()
                    if (~is_cinc).any():
                        s_aim += float(aim_vec[~is_cinc].sum().item()); n_aim_tot += int((~is_cinc).sum().item())
                    if is_cinc.any():
                        s_ce += float(ce_vec[is_cinc].sum().item()); n_ce_tot += int(is_cinc.sum().item())
                    (l_mix / float(rt_mod.GRAD_ACCUM)).backward()
                    del aim_vec, ce_vec, l_mix

                if kl_ptr + rt_mod.KL_MB > len(kl_pool):
                    kl_perm = rng.permutation(len(kl_pool)); kl_ptr = 0
                kr = [int(kl_pool[int(x)]) for x in kl_perm[kl_ptr : kl_ptr + rt_mod.KL_MB]]; kl_ptr += rt_mod.KL_MB
                inp_k, att_k = rt_mod.make_kl_batch(pack, kr, pad_id, device)
                with torch.inference_mode():
                    lr_k = ref(input_ids=inp_k, attention_mask=att_k, use_cache=False).logits
                ls_k = stu(input_ids=inp_k, attention_mask=att_k, use_cache=False).logits
                l_kl, _ = rt_mod.sync_mod.compute_do_no_harm_top32_kl(ls_k, lr_k, inp_k, att_k, top_k=rt_mod.KL_TOP_K)
                s_kl += float(l_kl.item()) / rt_mod.GRAD_ACCUM
                del lr_k, ls_k
                ((rt_mod.LAMBDA_KL * l_kl) / float(rt_mod.GRAD_ACCUM)).backward()
                del l_kl

            gn = float(torch.nn.utils.clip_grad_norm_(sp["params"], rt_mod.GRAD_CLIP).item())
            opt.step()
            if step == FULL_STEPS:
                last_m = {
                    "step": step, "lr": round(cur_lr, 7),
                    "aim_mean": round(s_aim / max(1, n_aim_tot), 4) if mode_kind == "MIXLOSS" else 0.0,
                    "ce_mean": round(s_ce / max(1, n_ce_tot), 4) if mode_kind == "MIXLOSS" else round(s_ce, 4),
                    "kl": round(s_kl, 5), "gnorm": round(gn, 4),
                }

        audit = rt_mod.export_delta_and_merge(stu, base_sd_cpu, sp["dq"], sp["dk"], heads, base_tag="step0", save_path=delta_path)
    return {
        "mode_kind": mode_kind, "lr": lr, "seed": seed,
        "heads": [f"L{l}H{h}" for l, h in heads],
        "parity_max_abs_diff": par_err,
        "final_step_metrics": last_m,
        "merge_audit": audit,
        "train_elapsed_sec": round(time.time() - t0, 2),
    }


def mode_self_test() -> None:
    t0 = time.time()
    assert rt_mod.head_kv_spec(S2_HEADS)["n_trainable_params"] == 393216
    assert rt_mod.head_kv_spec(CTRL_S2_HEADS)["n_trainable_params"] == 393216
    assert decide_s2g_nc(0.95, 1.0, 1.0, 1.0, 0.96, 0.95)["label"] == "CUE_NOT_NEEDED"
    assert decide_s2g_nc(0.45, 1.0, 1.0, 1.0, 0.96, 0.95)["label"] == "RULE_NEEDS_THE_CUE"
    assert decide_s2g_nc(0.75, 1.0, 1.0, 1.0, 0.96, 0.95)["label"] == "MIXED"
    assert decide_s2g_mixloss(0.75, 0.94, 0.88)["label"] == "BEST_OF_BOTH"
    assert decide_s2g_mixloss(0.65, 0.94, 0.88)["label"] == "NOT_BEST_OF_BOTH"
    print(json.dumps({"status": "SELF_TEST_PASS", "script_sha256": sha256_file(Path(__file__)), "elapsed_sec": round(time.time() - t0, 3)}))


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
    out_ckpt_dir = Path(args.out_ckpt_dir) if args.out_ckpt_dir else home / "systemone/saved_livesync_ckpts/selective_repair"
    data_dir = Path(args.data_dir) if args.data_dir else home / "systemone/saved_livesync_ckpts/dreamer_data_backup/data"
    out_p = Path(args.out_json)
    meta_sidecar = out_ckpt_dir / "cue_or_rule_train_meta_20261206.json"
    bnd_ref = json.loads((OUT_DIR_DEFAULT / "exploratory_boundary_report.json").read_text())

    snap_06 = hf_hub / f"models--Qwen--Qwen3-0.6B-Base/snapshots/{REV_Q06}"
    tok = AutoTokenizer.from_pretrained(str(snap_06), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    d10_tids = np.array([int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)], dtype=np.int32)
    tid_to_digit = {int(d10_tids[d]): str(d) for d in range(10)}
    tid_one = int(d10_tids[1])

    print("[INIT] Building shared eval splits, 5f5641d5 mix, & comment-stripped NC mix ...", flush=True)
    excl, ev = p1_mod.collect_all_eval_prompts()
    c2, scope_eval = ev["c2"], ev["scope_eval"]
    lk2_fresh, lk3_fresh = ev["lk2_fresh"], ev["lk3_fresh"]
    r1_fresh, th_fresh = ev["r1_fresh"], ev["th_fresh"]
    base_items, base_meta = p1_mod.build_guarded_train_mix_20261280(tok, excl)
    assert base_meta["mix_prompts_sha256"] == EXPECTED_BASE_MIX_SHA
    nc_items, nc_meta = build_nc_mix_from_base(tok, base_items, excl)
    print(f"  [BASE MIX OK] sha={base_meta['mix_prompts_sha256']} N={len(base_items)}", flush=True)
    print(f"  [NC   MIX OK] sha={nc_meta['mix_prompts_sha256_nc']} stripped_py={nc_meta['n_scope_py_stripped']} ov={nc_meta['n_eval_overlap_cmt_and_stripped']}", flush=True)

    pack = rt_mod.load_frames_pack_ids(str(data_dir / "live_sync_frames_pack.npz"))
    he_rows = json.loads((data_dir / "humaneval_164.json").read_text())
    mb_rows = json.loads((data_dir / "sanitized-mbpp.json").read_text())
    wt2_lines = json.loads((data_dir / "wikitext2_raw_test.json").read_text())
    vault_texts = [str(json.loads(l)["text"]) for l in (data_dir / "fresh_code_vault_1000.jsonl").read_text().splitlines() if l.strip()]
    r2_probs, _ = ob_mod.prepare_r2_r3_problems(he_rows, mb_rows, tok)
    n_r2 = len(r2_probs); assert n_r2 == 455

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

    stu = AutoModelForCausalLM.from_pretrained(str(snap_06), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to(device)
    stu.eval()
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in stu.state_dict().items()}

    # Startup logit parity assert
    chk = [x["input_ids"] for x in base_items[:8]]
    ml = max(len(x) for x in chk)
    ic = torch.full((8, ml), pad_id, dtype=torch.long, device=device)
    ac = torch.zeros((8, ml), dtype=torch.long, device=device)
    for j, x in enumerate(chk):
        ic[j, : len(x)] = torch.tensor(x, dtype=torch.long, device=device); ac[j, : len(x)] = 1
    with torch.inference_mode():
        rl = stu(input_ids=ic, attention_mask=ac, use_cache=False).logits
        lc = torch.tensor([len(x) - 1 for x in chk], dtype=torch.long, device=device)
        rd10 = rl[torch.arange(8, device=device), lc].index_select(1, torch.tensor(d10_tids.tolist(), device=device)).float().cpu().numpy()
    _, c10 = bnd_mod.eval_final_fp32_batched(stu, chk, pad_id, d10_tids.tolist(), batch_size=8)
    par_diff = float(np.max(np.abs(c10 - rd10)))
    assert par_diff < 0.25
    print(f"  [STARTUP PARITY OK] max|diff|={par_diff:.5f}", flush=True)

    ref = AutoModelForCausalLM.from_pretrained(str(snap_06), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to(device)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    saved_meta: dict[str, Any] = json.loads(meta_sidecar.read_text()) if meta_sidecar.exists() else {}
    arm_jobs = []
    for gn, mk, lrv in ARM_SPECS:
        for sd in SEEDS_3:
            arm_jobs.append({"arm": f"{gn}_s{sd}", "group": gn, "mode_kind": mk, "lr": lrv, "seed": sd, "heads": HEAD_GROUPS[gn], "delta_path": out_ckpt_dir / f"delta_{gn}_s{sd}.pt"})

    print("\n==================== [STAGE 1] TRAINING CUE OR RULE (9 ARMS) ====================", flush=True)
    checked_mix = False
    for ti, jb in enumerate(arm_jobs):
        if jb["delta_path"].exists():
            print(f"  [SKIP  {ti+1}/9] {jb['arm']} (exists)", flush=True)
            continue
        mk = jb["mode_kind"]
        src = nc_items if mk == "NC_CE" else base_items
        dp = (mk == "MIXLOSS" and not checked_mix)
        tm = train_arm(stu, ref, base_sd_cpu, mk, src, pack, pad_id, device, jb["heads"], jb["lr"], jb["seed"], jb["delta_path"], verify_parity=dp)
        if dp:
            checked_mix = True
        saved_meta[jb["arm"]] = tm
        meta_sidecar.write_text(json.dumps(saved_meta, indent=2))
        print(f"  [TRAIN {ti+1}/9] {jb['arm']:17s} {tm['train_elapsed_sec']:5.1f}s | fin={tm['final_step_metrics']} | par={tm['parity_max_abs_diff']} | sha={tm['merge_audit']['delta_sha256'][:10]}", flush=True)

    del ref
    gc.collect()
    torch.cuda.empty_cache()

    # STAGE 2: EXACT PART 1 / PART 2 EVAL SUITE (10 arms)
    all_cls_set: set[int] = set(int(x) for x in d10_tids)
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
    lk3_cells = [(x["layout"], bool(x["is_recent"])) for x in lk3_fresh]

    eval_list = ["untouched"] + [j["arm"] for j in arm_jobs]
    job_by_arm = {j["arm"]: j for j in arm_jobs}
    st_scores, cinc_attn_sc, thread_scores, r2_fc_raw, nll_scores = {}, {}, {}, {}, {}
    r1_gens, r2_2c_gens, he_gens, mb_gens = {}, {}, {}, {}

    print(f"\n==================== [STAGE 2] FULL GPU EVAL ({len(eval_list)} ARMS) ====================", flush=True)
    for ai, arm_name in enumerate(eval_list):
        ta = time.time()
        if arm_name == "untouched":
            stu.load_state_dict(base_sd_cpu, strict=True)
        else:
            rt_mod.apply_saved_delta(stu, base_sd_cpu, job_by_arm[arm_name]["delta_path"])
        stu.eval()

        ft1, clg = bnd_mod.eval_final_fp32_batched(stu, st_ids, pad_id, all_cls, batch_size=64)
        a_sc: dict[str, Any] = {}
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
            if k == "lk3_fresh":
                rec["by_cell"] = {f"{ly}_{'r' if rc else 'nr'}": round(float(np.mean([ha[i] for i, c in enumerate(lk3_cells) if c == (ly, rc)])), 5) for ly, rc in sorted(set(lk3_cells))}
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

        print(f"  [EVAL {ai+1:2d}/{len(eval_list)}] {arm_name:17s} ({time.time()-ta:4.1f}s) | lk2={a_sc['lk2_fresh']['said_any']:.3f} l3A3={a_sc['c2:lookup_3assign:A3']['said_any']:.3f} cIncA3={a_sc['c2:compute_inc:A3']['said_any']:.3f} Py={a_sc['scope:V1:A']['said_any']:.2f}/{a_sc['scope:V2:A']['said_any']:.2f} nc={a_sc['scope:V1:A_nocomment']['said_any']:.2f}/{a_sc['scope:V2:A_nocomment']['said_any']:.2f} wt2={wt2:.4f}", flush=True)

    # STRICT RULE (b): unload GPU before CPU sandbox
    del stu, base_sd_cpu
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
        r1_keys[arm] = [_reg(((x["preamble"] + "\n" if x["preamble"] else "") + x["stub"] + g + "\n" + x["test_code"])) for x, g in zip(r1_fresh, r1_gens[arm])]
        r2_keys[arm] = [_reg(pr["imports_prefix"] + pr["stub"] + g + pr["test_tail"]) for pr, g in zip(r2_probs, r2_2c_gens[arm])]
        he_keys[arm] = [_reg(r["prompt"] + g + "\n" + r["test"] + f"\ncheck({r['entry_point']})\n") for r, g in zip(he_rows, he_gens[arm])]
        mb_keys[arm] = [_reg("\n".join(r.get("test_imports", [])) + "\n" + mp + g + "\n" + "\n".join(r["test_list"]) + "\n") for r, mp, g in zip(mb_rows, mb_prompts, mb_gens[arm])]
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
    r0_bnd = bnd_ref["group_3seed_summary"]["TASK_3s"]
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
    grp_map = {"untouched": ["untouched"], **{gn: [f"{gn}_s{s}" for s in SEEDS_3] for gn in ("S2g_NC", "S2g_MIXLOSS", "CTRL_S2g_NC")}}
    grp_summary: dict[str, Any] = {}
    for gi, (gn, arms) in enumerate(grp_map.items()):
        p_n = 0 if gn == "untouched" else 393216
        p3 = _p12(arms, True); p2 = _p12(arms, False)
        sv3 = p1_mod.decide_selective_label(float(np.mean([p3[f] for f in p1_mod.HELP_5_FAMS])), r0_help_a3, {k: p3[k] for k in p1_mod.GUARD_3_FAMS}, {k: unt_a3[k] for k in p1_mod.GUARD_3_FAMS})
        sv2 = p1_mod.decide_selective_label(float(np.mean([p2[f] for f in p1_mod.HELP_5_FAMS])), r0_help_a2, {k: p2[k] for k in p1_mod.GUARD_3_FAMS}, {k: unt_a2[k] for k in p1_mod.GUARD_3_FAMS})
        v1a = float(np.mean([st_scores[a]["scope:V1:A"]["said_any"] for a in arms]))
        v2a = float(np.mean([st_scores[a]["scope:V2:A"]["said_any"] for a in arms]))
        v1nc = float(np.mean([st_scores[a]["scope:V1:A_nocomment"]["said_any"] for a in arms]))
        v2nc = float(np.mean([st_scores[a]["scope:V2:A_nocomment"]["said_any"] for a in arms]))
        v1b = float(np.mean([st_scores[a]["scope:V1:B"]["said_any"] for a in arms]))
        v2b = float(np.mean([st_scores[a]["scope:V2:B"]["said_any"] for a in arms]))
        om = np.mean([_ord_vec(a) for a in arms], axis=0)
        lm = np.mean([_lff_vec(a) for a in arms], axis=0)
        r1m = np.mean([r1_hits[a] for a in arms], axis=0)
        r2m = np.mean([r2_hits[a] for a in arms], axis=0)
        hem = np.mean([he_hits[a] for a in arms], axis=0)
        mbm = np.mean([mb_hits[a] for a in arms], axis=0)
        def _sc_lbl(x1: float, x2: float) -> str:
            if x1 >= 0.80 and x2 >= 0.80: return "TRACKS_SCOPE"
            if x1 <= 0.20 and x2 >= 0.80: return "NEWEST_RULE"
            if x1 >= 0.80 and x2 <= 0.20: return "FIRST_RULE"
            return "MIXED"
        cs2 = sorted(st_scores[arms[0]]["lk2_fresh"]["by_cell"])
        grp_summary[gn] = {
            "arms": arms, "n_trainable_params": p_n, "trainable_weight_pct": round(100.0*p_n/596049920.0, 4),
            "lookup_2a_fresh_1280": round(float(np.mean([st_scores[a]["lk2_fresh"]["said_any"] for a in arms])), 5),
            "lookup_3a_fresh_1280": round(float(np.mean([st_scores[a]["lk3_fresh"]["said_any"] for a in arms])), 5),
            "lookup_2a_by_cell": {c: round(float(np.mean([st_scores[a]["lk2_fresh"]["by_cell"][c] for a in arms])), 4) for c in cs2},
            "lookup_3a_by_cell": {c: round(float(np.mean([st_scores[a]["lk3_fresh"]["by_cell"][c] for a in arms])), 4) for c in cs2},
            "c2_primary_A3": {
                "lookup_2assign_any": round(float(np.mean([st_scores[a]["c2:lookup_2assign:A3"]["said_any"] for a in arms])), 5),
                "lookup_3assign_any": round(float(np.mean([st_scores[a]["c2:lookup_3assign:A3"]["said_any"] for a in arms])), 5),
                "compute_inc_any": round(float(np.mean([st_scores[a]["c2:compute_inc:A3"]["said_any"] for a in arms])), 5),
                "compute_inc_rst8": round(float(np.mean([st_scores[a]["c2:compute_inc:A3"]["said_rst"] for a in arms])), 5),
                "compute_inc_initx_10d": round(float(np.mean([st_scores[a]["c2:compute_inc:A3"]["comp_initx_10d"] for a in arms])), 5),
                "compute_inc_pred_1_any": round(float(np.mean([st_scores[a]["c2:compute_inc:A3"]["pred_digit_1_any"] for a in arms])), 5),
                "compute_inc_pred_1_neq1": round(float(np.mean([st_scores[a]["c2:compute_inc:A3"]["pred_digit_1_when_init_neq1"] for a in arms])), 5),
            },
            "c2_hinted_A2": {
                "compute_inc_any": round(float(np.mean([st_scores[a]["c2:compute_inc:A2"]["said_any"] for a in arms])), 5),
                "compute_inc_initx_10d": round(float(np.mean([st_scores[a]["c2:compute_inc:A2"]["comp_initx_10d"] for a in arms])), 5),
                "compute_inc_pred_1_any": round(float(np.mean([st_scores[a]["c2:compute_inc:A2"]["pred_digit_1_any"] for a in arms])), 5),
            },
            "scope_v1_v2_20261270": {
                "python_A": {"V1": round(v1a, 5), "V2": round(v2a, 5), "label": _sc_lbl(v1a, v2a)},
                "python_A_nocomment_diag": {"V1": round(v1nc, 5), "V2": round(v2nc, 5), "label": _sc_lbl(v1nc, v2nc)},
                "prose_B": {"V1": round(v1b, 5), "V2": round(v2b, 5), "label": _sc_lbl(v1b, v2b)},
            },
            "c2_var_shadowing": {
                "A_any": round(float(np.mean([st_scores[a]["c2:var_shadowing:A"]["said_any"] for a in arms])), 5),
                "B_any": round(float(np.mean([st_scores[a]["c2:var_shadowing:B"]["said_any"] for a in arms])), 5),
                "pooled_any": p3["var_shadowing"],
            },
            "held_out_pooled": {f: p3[f] for f in ("instruction_override", "pronoun_reference", "alias_chain")},
            "c2_all12_pooled_A3": p3, "c2_all12_pooled_A2": p2,
            "selective_verdict_A3": sv3, "selective_verdict_A2": sv2,
            "compute_inc_4head_attn_mean": {fm: {h: {"init_x": round(float(np.mean([cinc_attn_sc[a][fm][h]["init_x"] for a in arms])), 4), "inc_one": round(float(np.mean([cinc_attn_sc[a][fm][h]["inc_one"] for a in arms])), 4)} for h in sorted(cinc_attn_sc[arms[0]][fm])} for fm in ("A3", "A2")},
            "thread_check_fresh_480": {k: round(float(np.mean([thread_scores[a][k] for a in arms])), 5) for k in ("exact_latest", "mixed_total", "unmapped_digit")},
            "open_book_R1_fresh_640": {"note": "OPEN-BOOK SCORE ONLY", "overall": round(float(r1m.mean()), 5), "minus_unt": bnd_mod.boot_ci_975(r1m - r1_hits["untouched"], seed=202612960+gi*10+1), "stale_320": round(float(r1m[r1_stale_m].mean()), 5), "fresh_320": round(float(r1m[~r1_stale_m].mean()), 5)},
            "open_book_R2_455": {"note": "OPEN-BOOK SCORE ONLY", "fc_lff_outrank": round(float(lm.mean()), 5), "fc_lff_minus_unt": bnd_mod.boot_ci_975(lm - u_lff, seed=202612960+gi*10+2), "fc_ORDER_2nd_minus_1st": round(float(om.mean()), 5), "fc_ORDER_minus_unt": bnd_mod.boot_ci_975(om - u_ord, seed=202612960+gi*10+3), "gen_2c_lff_pass": round(float(r2m.mean()), 5), "gen_2c_lff_minus_unt": bnd_mod.boot_ci_975(r2m - r2_hits["untouched"], seed=202612960+gi*10+4)},
            "cost_measures": {"note": "HumanEval and MBPP reported strictly as cost measures; no gain claimed.", "wt2_nll": round(float(np.mean([nll_scores[a]["wt2_nll"] for a in arms])), 6), "dWT2": round(float(np.mean([nll_scores[a]["wt2_nll"] - u_wt2 for a in arms])), 6), "dVault": round(float(np.mean([nll_scores[a]["vault_nll"] - u_vlt for a in arms])), 6), "HE_pass1": round(float(hem.mean()), 5), "HE_minus_unt": bnd_mod.boot_ci_975(hem - he_hits["untouched"], seed=202612960+gi*10+5), "MBPP_pass1": round(float(mbm.mean()), 5), "MBPP_minus_unt": bnd_mod.boot_ci_975(mbm - mb_hits["untouched"], seed=202612960+gi*10+6)},
        }

    nc_g = grp_summary["S2g_NC"]; mx_g = grp_summary["S2g_MIXLOSS"]
    ver_nc = decide_s2g_nc(
        nc_g["scope_v1_v2_20261270"]["python_A_nocomment_diag"]["V1"],
        nc_g["scope_v1_v2_20261270"]["python_A_nocomment_diag"]["V2"],
        nc_g["scope_v1_v2_20261270"]["python_A"]["V1"],
        nc_g["scope_v1_v2_20261270"]["python_A"]["V2"],
        nc_g["lookup_2a_fresh_1280"],
        nc_g["c2_primary_A3"]["compute_inc_any"],
    )
    ver_mx = decide_s2g_mixloss(
        mx_g["scope_v1_v2_20261270"]["python_A_nocomment_diag"]["V1"],
        mx_g["c2_primary_A3"]["compute_inc_any"],
        mx_g["lookup_2a_fresh_1280"],
    )

    report = {
        "status": "OK",
        "experiment": "CUE_OR_RULE",
        "authority_ref": "Author Note 2026-12-06 ~16:50 PT Item 5",
        "fp32_readout_note": "Single-token accuracy uses the fp32 read-out, which matches fp64 on 400 of 400 items; the bf16 read-out matches on 379 (bs=32).",
        "pair_silenced_cinc_ref_7b15083": {"A2": 0.775, "A3": 0.581},
        "loss_design_note": "S2g_MIXLOSS uses lr=1e-4 (matching Part 1 S2g_AIM & Part 2 mixed R3; pure CE S2g_NC & CTRL_S2g_NC use lr=3e-4), computing uniform per-item batch mean of fp32 AIM NLL (mean over L19H4, L19H5; forward pass is bf16) on lookup+scope items (6,000/8,000) and fp32 answer CE on compute_inc items (2,000/8,000) + lambda_kl=1.0 top-32 KL vs untouched ref.",
        "open_book_disclaimer": "R1 and R2 numbers are OPEN-BOOK SCORES ONLY.",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__)),
        "script_sha256_provenance": {
            "train_commit": "abcab9d",
            "train_script_sha256": "8380ebf9a8a92b7f2719103c625fbeff6e255c97dc3dee37cbe16bdf8efe02aa",
            "train_outputs": ["S2g_NC_s101..103", "S2g_MIXLOSS_s101..103", "CTRL_S2g_NC_s101..103"],
            "eval_script_sha256": sha256_file(Path(__file__)),
            "diff_summary": "Stage 3 sandbox harness key fix only (r1_fresh preamble/stub/test_code + errors=replace, matching Part 2); zero training/loss/eval lines changed.",
        },
        "startup_logit_parity_max_abs_diff": round(par_diff, 6),
        "base_mix_meta": base_meta,
        "nc_mix_meta": nc_meta,
        "verdicts": {"S2g_NC": ver_nc, "S2g_MIXLOSS": ver_mx},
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
    r_sha = sha256_file(out_p)
    print(f"\n=== VERDICTS ===\n  S2g_NC     : {ver_nc}\n  S2g_MIXLOSS: {ver_mx}", flush=True)
    print(f"[DONE] Wrote {out_p.name} ({out_p.stat().st_size/1024:.1f} KB, sha={r_sha}) in {report['elapsed_sec']:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument("--hf-hub-dir", default="")
    ap.add_argument("--out-ckpt-dir", default="")
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--out-json", default=str(OUT_DIR_DEFAULT / "exploratory_cue_or_rule_report.json"))
    args = ap.parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
