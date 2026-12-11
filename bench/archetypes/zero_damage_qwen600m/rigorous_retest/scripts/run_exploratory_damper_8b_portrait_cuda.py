#!/usr/bin/env python3
"""TRAIN THE DAMPERS — Step 4: HEALTHY DAMPER PORTRAIT on Qwen3-8B-Base (~21:25 PT).

Forward-only on untouched Qwen/Qwen3-8B-Base @ 49e3418fbbbca6ecbdf9608b4d22e5a407081db4
(36L, d=4096, 32Q/8KV, hd=128; same Qwen3 lineage as 0.6B/1.7B, NOT independent).

Ranks heads after 8B chooser-type heads {L23H4, L24H23, L28H0, L29H11} by linear c10
push on the chooser-attended digit on s2a (py_nr + pr_nr mean, most negative first),
matching DAMPER ON THE 1.7B:
  - Primary band: L30-L35 (192 heads strictly after all 4 chooser heads)
  - Companion band: L24-L35 excl. choosers (381 heads)

Evaluates top-3 + 2 disjoint layer-matched random 3-head controls on BOTH discovery s2a
and disjoint fresh lk2_fresh (zero selection bias!), s3a, and compute_inc A3/A2/B:
  - c10 push on right vs wrong (look-ups) and ans vs init_x (compute_inc)
  - eager attention on newest / first / mid / starting_value (init_x) / other
  - zeroing d_acc on non-ceiling cells (< 0.95), else labeled untestable_at_ceiling.

Exploratory, zero paper/ edits, zero raw text stored in JSON.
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
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_5model_forward_bundle_cuda as fb_mod  # noqa: E402
import run_exploratory_boundary_cuda as bnd_mod  # noqa: E402
import run_exploratory_clean_wording_and_hint_cuda as cw_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_selective_repair_part1_cuda as p1_mod  # noqa: E402
import run_exploratory_suppressors_cuda as sup_mod  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REV_Q8B = "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"
CHOOSERS_8B: tuple[tuple[int, int], ...] = ((23, 4), (24, 23), (28, 0), (29, 11))
N_HEADS_Q = 32
HEAD_DIM = 128
SEED_CTRL_8B = 20261316  # disjoint new seed
CEILING_BAR = 0.95

V4_DIR = SCRIPT_DIR.parent / "v4_reasoning_unlock"
OUT_JSON = V4_DIR / "exploratory_damper_8b_portrait_report.json"

FP32_NOTE = (
    "Single-token accuracy uses the fp32 read-out, which matches fp64 on 400 of 400 items; "
    "the bf16 read-out matches on 379 (bs=32)."
)
SELF_REPAIR_NOTE = (
    "Later heads can compensate (self-repair, McDougall et al. 2023), "
    "so zeroing effects are lower bounds."
)
LINEAGE_NOTE = (
    "Qwen/Qwen3-8B-Base shares the Qwen3 model lineage with 0.6B and 1.7B "
    "(NOT counted as an independent lineage)."
)


def default_hf_hub() -> Path:
    return Path.home() / ".cache" / "huggingface" / "hub"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def fmt_h(hs: tuple[tuple[int, int], ...]) -> list[str]:
    return [f"L{li}H{hi}" for li, hi in hs]


def sample_two_layer_matched(
    target: tuple[tuple[int, int], ...],
    forbidden: set[tuple[int, int]],
    rng: random.Random,
) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
    cnt_by_l = Counter(li for li, _ in target)
    ca: list[tuple[int, int]] = []
    cb: list[tuple[int, int]] = []
    for li, k in sorted(cnt_by_l.items()):
        pool = [h for h in range(N_HEADS_Q) if (li, h) not in forbidden]
        assert len(pool) >= 2 * k, f"Layer {li} pool {len(pool)} < {2 * k}"
        picks = rng.sample(pool, 2 * k)
        ca.extend((li, h) for h in picks[:k])
        cb.extend((li, h) for h in picks[k:])
    return tuple(sorted(ca)), tuple(sorted(cb))


def decide_8b_portrait_verdict(
    c10_right: float,
    c10_wrong: float,
    ctrl_a_right: float,
    ctrl_a_wrong: float,
    ctrl_b_right: float,
    ctrl_b_wrong: float,
    c10_cinc_ref: float,
) -> dict[str, Any]:
    """Registered Step 4 verdict (~21:25 PT) on look-ups."""
    min_grp = min(c10_right, c10_wrong)
    min_ctrl = min(ctrl_a_right, ctrl_a_wrong, ctrl_b_right, ctrl_b_wrong)
    neg_r = max(-c10_right, 0.0)
    neg_w = max(-c10_wrong, 0.0)
    neg_ci = max(-c10_cinc_ref, 0.0)
    has_neg_beyond_ctrl = (min_grp < 0.0) and (min_grp < min_ctrl - 1e-9)

    if not has_neg_beyond_ctrl:
        lbl = "NO_DAMPER"
    elif neg_ci > 1e-6 and neg_r < 0.25 * neg_ci and neg_w < 0.25 * neg_ci:
        lbl = "PARKS_ON_LOOKUPS"
    elif c10_right < 0.0 and neg_r >= 2.0 * neg_w:
        lbl = "FOLLOWS_THE_CHOICE"
    elif c10_wrong < 0.0 and neg_w >= 2.0 * neg_r:
        lbl = "PUSHES_THE_WRONG_ONE"
    else:
        lbl = "MIXED"
    return {
        "label": lbl,
        "prediction": "FOLLOWS_THE_CHOICE",
        "c10_right": round(c10_right, 5),
        "c10_wrong": round(c10_wrong, 5),
        "ctrl_min_c10": round(min_ctrl, 5),
        "c10_cinc_ref_init_x": round(c10_cinc_ref, 5),
        "ratio_neg_r_to_w": round(neg_r / max(neg_w, 1e-9), 4) if neg_r > 0 else 0.0,
        "ratio_neg_w_to_r": round(neg_w / max(neg_r, 1e-9), 4) if neg_w > 0 else 0.0,
        "ratio_max_lk_to_cinc": round(max(neg_r, neg_w) / neg_ci, 4) if neg_ci > 1e-9 else None,
    }


def make_right_padded(batch_ids: list[list[int]], pad_id: int, device: Any) -> tuple[Any, Any, Any]:
    import torch

    bs = len(batch_ids)
    ml = max(len(x) for x in batch_ids)
    inp = torch.full((bs, ml), pad_id, dtype=torch.long, device=device)
    am = torch.zeros((bs, ml), dtype=torch.long, device=device)
    last = torch.empty(bs, dtype=torch.long, device=device)
    for i, seq in enumerate(batch_ids):
        n = len(seq)
        inp[i, :n] = torch.tensor(seq, dtype=torch.long, device=device)
        am[i, :n] = 1
        last[i] = n - 1
    return inp, am, last


def set_qwen_attn_impl(model: Any, impl: str, only_layers: set[int] | None = None) -> None:
    lm = getattr(model, "model", model)
    if only_layers is None:
        model.config._attn_implementation = impl
        if hasattr(lm, "config"):
            lm.config._attn_implementation = impl
    for li, lay in enumerate(lm.layers):
        if only_layers is None or li in only_layers:
            lay.self_attn.config._attn_implementation = impl


def mode_self_test() -> None:
    rng = random.Random(SEED_CTRL_8B)
    t3 = ((30, 1), (32, 5), (32, 19))
    ca, cb = sample_two_layer_matched(t3, set(t3) | set(CHOOSERS_8B), rng)
    assert set(ca).isdisjoint(set(cb)) and set(ca).isdisjoint(set(t3))
    assert decide_8b_portrait_verdict(-0.8, -0.2, -0.05, 0.01, -0.04, 0.02, -0.9)["label"] == "FOLLOWS_THE_CHOICE"
    assert decide_8b_portrait_verdict(-0.2, -0.8, -0.05, 0.01, -0.04, 0.02, -0.9)["label"] == "PUSHES_THE_WRONG_ONE"
    assert decide_8b_portrait_verdict(-0.1, -0.05, -0.01, 0.01, -0.01, 0.01, -1.0)["label"] == "PARKS_ON_LOOKUPS"
    assert decide_8b_portrait_verdict(-0.02, 0.05, -0.05, 0.01, -0.04, 0.02, -0.9)["label"] == "NO_DAMPER"
    assert decide_8b_portrait_verdict(-0.6, -0.5, -0.05, 0.01, -0.04, 0.02, -0.9)["label"] == "MIXED"
    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "sample_ctrls": [fmt_h(ca), fmt_h(cb)],
    }))


def mode_run(args: argparse.Namespace) -> None:
    t0 = time.time()
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    script_sha = sha256_file(Path(__file__).resolve())
    snap = Path(args.hf_hub) / "models--Qwen--Qwen3-8B-Base" / "snapshots" / REV_Q8B
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    d10_tids = [int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]

    _, ev = p1_mod.collect_all_eval_prompts()
    s2a = gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=160)
    s3a = gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=160)

    def _prep_lk(rows: list[dict[str, Any]], is3: bool = False) -> dict[str, Any]:
        ids, pn, pf, pm, vn, vf = [], [], [], [], [], []
        for x in rows:
            p = x["prompt"]
            seq = tok.encode(p, add_special_tokens=True)
            sn = x["spans"][x["k_ans"]]
            sf = x["spans"][x["k_first"] if is3 else x["stale_stmt_idxs"][0]]
            p_n = sup_mod.locate_span_tok(tok, p, sn["val_s"], sn["val_e"], True)
            p_f = sup_mod.locate_span_tok(tok, p, sf["val_s"], sf["val_e"], True)
            an = int(x["ans_val"])
            af = int(x["val_first"] if is3 else x["stale_vals"][0])
            assert seq[p_n] == d10_tids[an] and seq[p_f] == d10_tids[af]
            ids.append(seq); pn.append(p_n); pf.append(p_f); vn.append(an); vf.append(af)
            if is3:
                sm = x["spans"][x["k_mid"]]
                pm.append(sup_mod.locate_span_tok(tok, p, sm["val_s"], sm["val_e"], True))
            else:
                pm.append(-1)
        return {"ids": ids, "pn": np.array(pn), "pf": np.array(pf), "pm": np.array(pm), "vn": np.array(vn), "vf": np.array(vf), "is3": is3}

    def _prep_cinc(rows: list[dict[str, Any]], xform: Any) -> dict[str, Any]:
        ids, px, va, vx = [], [], [], []
        for x in rows:
            p = xform(x["prompt"])
            seq = tok.encode(p, add_special_tokens=True)
            an, ax = int(x["ans_str"]), int(x["comp_str"])
            pos_x = next((k for k, t in enumerate(seq) if t == d10_tids[ax]), -1)
            assert pos_x >= 0
            ids.append(seq); px.append(pos_x); va.append(an); vx.append(ax)
        return {"ids": ids, "px": np.array(px), "va": np.array(va), "vx": np.array(vx)}

    lk_sets = {
        "s2a_py_nr": _prep_lk([x for x in s2a if x["layout"] == "python_assign" and not x["is_recent"]]),
        "s2a_pr_nr": _prep_lk([x for x in s2a if x["layout"] == "prose_ledger" and not x["is_recent"]]),
        "lk2_py_nr": _prep_lk([x for x in ev["lk2_fresh"] if x["layout"] == "python_assign" and not x["is_recent"]]),
        "lk2_pr_nr": _prep_lk([x for x in ev["lk2_fresh"] if x["layout"] == "prose_ledger" and not x["is_recent"]]),
        "s3a_py_nr": _prep_lk([x for x in s3a if x["layout"] == "python_assign" and not x["is_recent"]], is3=True),
        "s3a_pr_nr": _prep_lk([x for x in s3a if x["layout"] == "prose_ledger" and not x["is_recent"]], is3=True),
    }
    ci_sets = {
        "cinc_A3": _prep_cinc(ev["c2"]["compute_inc"]["A"], cw_mod.to_form_a3),
        "cinc_A2": _prep_cinc(ev["c2"]["compute_inc"]["A"], cw_mod.to_form_a2),
        "cinc_B": _prep_cinc(ev["c2"]["compute_inc"]["B"], lambda s: s),
    }

    # Load Qwen3-8B-Base (bf16, ~16 GB VRAM)
    model, lm, layers, norm, lm_head, _ = gc_mod.load_base_model(snap, "qwen3")
    model.eval()
    set_qwen_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    W_d10_f = W_lm.index_select(0, torch.tensor(d10_tids, dtype=torch.long, device=dev)).float()
    fn_w = norm.weight.detach().float()
    fn_eps = float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6)))
    n_layers = len(layers)
    assert n_layers == 36 and int(layers[30].self_attn.head_dim) == HEAD_DIM

    # Startup exact bf16 parity
    with torch.inference_mode():
        pi, pa, pl = make_right_padded(lk_sets["s2a_py_nr"]["ids"][:2], pad_id, dev)
        rl = model(input_ids=pi, attention_mask=pa, use_cache=False).logits[torch.arange(2, device=dev), pl, :]
        hl = lm(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state[torch.arange(2, device=dev), pl, :]
        par_bf16 = float((F.linear(hl, W_lm).float() - rl.float()).abs().max().item())
        assert par_bf16 < 1e-3, f"Parity fail: {par_bf16}"
    print(f"[STARTUP PARITY OK] bf16_max={par_bf16:.6f} layers={n_layers}", flush=True)

    # Pre-project W_O_h into 10-digit space? Careful: fn_scale varies per item (diagonal in d=4096)!
    # So compute (z_h @ W_O_h.T) * fn_scale @ W_d10_f.T directly on GPU per batch -> tiny [B, 10]!
    rank_layers = list(range(24, 36))
    ch_layers = sorted({li for li, _ in CHOOSERS_8B})

    def capture_c10_band_and_ch_att(dat: dict[str, Any], is_cinc: bool = False, bs: int = 8) -> dict[str, Any]:
        ids = dat["ids"]
        N = len(ids)
        c10_all = np.empty((N, len(rank_layers), N_HEADS_Q, 10), dtype=np.float32)
        ch_n = np.zeros(N, dtype=np.float32)
        ch_f = np.zeros(N, dtype=np.float32)
        if not is_cinc:
            set_qwen_attn_impl(model, "eager", only_layers=set(ch_layers))
        z_cur: dict[int, Any] = {}
        fn_cur: list[Any] = []
        cur_sl = (0, 0); cur_l: Any = None; cur_pn: Any = None; cur_pf: Any = None
        hks = []
        for li in rank_layers:
            def _mk_z(lii: int):
                def _pre(_m, args):
                    z = args[0]; bar = torch.arange(z.shape[0], device=z.device)
                    z_cur[lii] = z[bar, cur_l, :].view(z.shape[0], N_HEADS_Q, HEAD_DIM).float()
                return _pre
            hks.append(layers[li].self_attn.o_proj.register_forward_pre_hook(_mk_z(li)))
        def _fn(_m, args, _out):
            xt = args[0][torch.arange(args[0].shape[0], device=args[0].device), cur_l, :].float()
            fn_cur.append(torch.rsqrt(xt.pow(2).mean(dim=-1, keepdim=True) + fn_eps) * fn_w.view(1, -1))
        hks.append(norm.register_forward_hook(_fn))
        if not is_cinc:
            for li, hi in CHOOSERS_8B:
                def _mk_a(hh: int):
                    def _hk(_m, _a, ret):
                        aw = ret[1]; B = aw.shape[0]; bar = torch.arange(B, device=aw.device)
                        pr = aw[bar, hh, cur_l, :].float()
                        ch_n[cur_sl[0]:cur_sl[1]] += pr[bar, cur_pn].cpu().numpy() / len(CHOOSERS_8B)
                        ch_f[cur_sl[0]:cur_sl[1]] += pr[bar, cur_pf].cpu().numpy() / len(CHOOSERS_8B)
                    return _hk
                hks.append(layers[li].self_attn.register_forward_hook(_mk_a(hi)))
        try:
            with torch.inference_mode():
                for b0 in range(0, N, bs):
                    b1 = min(N, b0 + bs); cur_sl = (b0, b1); B = b1 - b0
                    inp, am, last = make_right_padded(ids[b0:b1], pad_id, dev)
                    cur_l = last
                    if not is_cinc:
                        cur_pn = torch.tensor(dat["pn"][b0:b1], dtype=torch.long, device=dev)
                        cur_pf = torch.tensor(dat["pf"][b0:b1], dtype=torch.long, device=dev)
                    z_cur.clear(); fn_cur.clear()
                    _ = lm(input_ids=inp, attention_mask=am, use_cache=False)
                    # [B, 10, d] = fn_scale[:, None, :] * W_d10_f[None, :, :]
                    fw_b = fn_cur[0].unsqueeze(1) * W_d10_f.unsqueeze(0)  # [B, 10, 4096]
                    for r_i, li in enumerate(rank_layers):
                        wo = layers[li].self_attn.o_proj.weight.detach().float()  # [4096, 4096]
                        # Project fw_b through wo: [B, 10, 4096] -> [B, 10, 32, 128]
                        pw = torch.matmul(fw_b, wo).view(B, 10, N_HEADS_Q, HEAD_DIM)
                        lg = torch.einsum("bhd,bchd->bhc", z_cur[li], pw)  # [B, 32, 10]
                        c10_all[b0:b1, r_i] = (lg - lg.mean(dim=-1, keepdim=True)).cpu().numpy()
        finally:
            for hk in hks:
                hk.remove()
            if not is_cinc:
                set_qwen_attn_impl(model, "sdpa", only_layers=set(ch_layers))
        return {"c10": c10_all, "ch_n": ch_n, "ch_f": ch_f}

    print("[STAGE 1] Capturing L24-L35 (384 heads) linear c10 + chooser attn...", flush=True)
    lk_caps = {k: capture_c10_band_and_ch_att(lk_sets[k], is_cinc=False, bs=8) for k in lk_sets}
    ci_caps = {k: capture_c10_band_and_ch_att(ci_sets[k], is_cinc=True, bs=8) for k in ci_sets}

    def head_lk_stats(cap: dict[str, Any], dat: dict[str, Any], heads: list[tuple[int, int]]) -> dict[str, float]:
        mat = sum(cap["c10"][:, li - 24, hi, :] for li, hi in heads)
        ar = np.arange(len(dat["vn"]))
        pn_win = cap["ch_n"] >= cap["ch_f"]
        att_d = np.where(pn_win, dat["vn"], dat["vf"])
        oth_d = np.where(pn_win, dat["vf"], dat["vn"])
        return {
            "c10_attended": round(float(mat[ar, att_d].mean()), 5),
            "c10_other": round(float(mat[ar, oth_d].mean()), 5),
            "c10_right": round(float(mat[ar, dat["vn"]].mean()), 5),
            "c10_wrong": round(float(mat[ar, dat["vf"]].mean()), 5),
            "frac_chooser_newest": round(float(pn_win.mean()), 4),
        }

    def head_ci_stats(cap: dict[str, Any], dat: dict[str, Any], heads: list[tuple[int, int]]) -> dict[str, float]:
        mat = sum(cap["c10"][:, li - 24, hi, :] for li, hi in heads)
        ar = np.arange(len(dat["va"]))
        return {
            "c10_ans": round(float(mat[ar, dat["va"]].mean()), 5),
            "c10_init_x": round(float(mat[ar, dat["vx"]].mean()), 5),
        }

    # Rank on s2a (py_nr + pr_nr mean c10_attended)
    ch_set = set(CHOOSERS_8B)
    ranked_24_35 = []
    for li in range(24, 36):
        for hi in range(N_HEADS_Q):
            if (li, hi) in ch_set:
                continue
            sp = head_lk_stats(lk_caps["s2a_py_nr"], lk_sets["s2a_py_nr"], [(li, hi)])
            sr = head_lk_stats(lk_caps["s2a_pr_nr"], lk_sets["s2a_pr_nr"], [(li, hi)])
            sc = head_ci_stats(ci_caps["cinc_A3"], ci_sets["cinc_A3"], [(li, hi)])
            ranked_24_35.append({
                "head": f"L{li}H{hi}", "layer": li, "h": hi,
                "mean_s2a_c10_att": round(0.5 * (sp["c10_attended"] + sr["c10_attended"]), 5),
                "s2a_py_c10_r": sp["c10_right"], "s2a_py_c10_w": sp["c10_wrong"],
                "s2a_pr_c10_r": sr["c10_right"], "s2a_pr_c10_w": sr["c10_wrong"],
                "cinc_A3_ans": sc["c10_ans"], "cinc_A3_init_x": sc["c10_init_x"],
            })
    ranked_24_35.sort(key=lambda r: r["mean_s2a_c10_att"])
    ranked_30_35 = [r for r in ranked_24_35 if r["layer"] >= 30]

    top3_30 = tuple(sorted((r["layer"], r["h"]) for r in ranked_30_35[:3]))
    top3_24 = tuple(sorted((r["layer"], r["h"]) for r in ranked_24_35[:3]))
    print("  [TOP-8 L30-35]:", [(r["head"], r["mean_s2a_c10_att"], r["s2a_pr_c10_r"], r["s2a_py_c10_r"], r["cinc_A3_init_x"]) for r in ranked_30_35[:8]], flush=True)
    print("  [TOP-8 L24-35]:", [(r["head"], r["mean_s2a_c10_att"], r["s2a_pr_c10_r"], r["s2a_py_c10_r"], r["cinc_A3_init_x"]) for r in ranked_24_35[:8]], flush=True)

    rng = random.Random(SEED_CTRL_8B)
    forb = set(top3_30) | set(top3_24) | ch_set
    c30_a, c30_b = sample_two_layer_matched(top3_30, forb, rng)
    c24_a, c24_b = sample_two_layer_matched(top3_24, forb | set(c30_a) | set(c30_b), rng) if top3_24 != top3_30 else (c30_a, c30_b)

    groups: dict[str, tuple[tuple[int, int], ...]] = {
        "TOP3_L30_35": top3_30,
        "CTRL_30_a": c30_a,
        "CTRL_30_b": c30_b,
    }
    if top3_24 != top3_30:
        groups["TOP3_L24_35"] = top3_24
        groups["CTRL_24_a"] = c24_a
        groups["CTRL_24_b"] = c24_b

    # Stage 2: Eager attention of top-3 heads + controls on newest/first/mid/init_x/other
    print("[STAGE 2] Capturing eager attention of top-3 damper heads...", flush=True)
    all_watch_h = sorted({h for g in groups.values() for h in g})
    watch_layers = sorted({li for li, _ in all_watch_h})

    def capture_watch_attn(dat: dict[str, Any], is_cinc: bool = False, bs: int = 8) -> dict[str, dict[str, float]]:
        ids = dat["ids"]; N = len(ids)
        set_qwen_attn_impl(model, "eager", only_layers=set(watch_layers))
        sums: dict[tuple[int, int], dict[str, float]] = {
            h: ({"init_x": 0.0, "other": 0.0} if is_cinc else ({"newest": 0.0, "first": 0.0, "mid": 0.0, "other": 0.0} if dat["is3"] else {"newest": 0.0, "first": 0.0, "other": 0.0}))
            for h in all_watch_h
        }
        by_l: dict[int, list[int]] = {}
        for li, hi in all_watch_h:
            by_l.setdefault(li, []).append(hi)
        cur_l: Any = None; cur_sl = (0, 0)
        hks = []
        for li, hs in by_l.items():
            def _mk(lii: int, hlist: list[int]):
                def _hk(_m, _a, ret):
                    aw = ret[1]; B = aw.shape[0]; bar = torch.arange(B, device=aw.device)
                    pr = aw[bar, :, cur_l, :].float()
                    b0, b1 = cur_sl
                    for hh in hlist:
                        if is_cinc:
                            px = torch.tensor(dat["px"][b0:b1], dtype=torch.long, device=aw.device)
                            vx = float(pr[bar, hh, px].sum().item())
                            sums[(lii, hh)]["init_x"] += vx
                            sums[(lii, hh)]["other"] += (B - vx)
                        else:
                            pn = torch.tensor(dat["pn"][b0:b1], dtype=torch.long, device=aw.device)
                            pf = torch.tensor(dat["pf"][b0:b1], dtype=torch.long, device=aw.device)
                            vn_ = float(pr[bar, hh, pn].sum().item())
                            vf_ = float(pr[bar, hh, pf].sum().item())
                            sums[(lii, hh)]["newest"] += vn_
                            sums[(lii, hh)]["first"] += vf_
                            if dat["is3"]:
                                pm = torch.tensor(dat["pm"][b0:b1], dtype=torch.long, device=aw.device)
                                vm_ = float(pr[bar, hh, pm].sum().item())
                                sums[(lii, hh)]["mid"] += vm_
                                sums[(lii, hh)]["other"] += (B - vn_ - vf_ - vm_)
                            else:
                                sums[(lii, hh)]["other"] += (B - vn_ - vf_)
                return _hk
            hks.append(layers[li].self_attn.register_forward_hook(_mk(li, hs)))
        try:
            with torch.inference_mode():
                for b0 in range(0, N, bs):
                    b1 = min(N, b0 + bs); cur_sl = (b0, b1)
                    inp, am, last = make_right_padded(ids[b0:b1], pad_id, dev)
                    cur_l = last
                    _ = lm(input_ids=inp, attention_mask=am, use_cache=False)
        finally:
            for hk in hks:
                hk.remove()
            set_qwen_attn_impl(model, "sdpa", only_layers=set(watch_layers))
        return {f"L{li}H{hi}": {k: round(v / N, 5) for k, v in d_.items()} for (li, hi), d_ in sums.items()}

    attn_report = {}
    for k in lk_sets:
        attn_report[k] = capture_watch_attn(lk_sets[k], is_cinc=False, bs=8)
    for k in ci_sets:
        attn_report[k] = capture_watch_attn(ci_sets[k], is_cinc=True, bs=8)

    # Collect per-group & per-head c10 stats
    c10_report: dict[str, Any] = {}
    for gnm, ghs in groups.items():
        c10_report[gnm] = {
            **{k: head_lk_stats(lk_caps[k], lk_sets[k], list(ghs)) for k in lk_sets},
            **{k: head_ci_stats(ci_caps[k], ci_sets[k], list(ghs)) for k in ci_sets},
            "per_head": {
                f"L{li}H{hi}": {
                    **{k: head_lk_stats(lk_caps[k], lk_sets[k], [(li, hi)]) for k in ("lk2_py_nr", "lk2_pr_nr", "s2a_py_nr", "s2a_pr_nr")},
                    "cinc_A3": head_ci_stats(ci_caps["cinc_A3"], ci_sets["cinc_A3"], [(li, hi)]),
                }
                for li, hi in ghs
            },
        }

    # Verdicts (~21:25 PT Step 4)
    verdicts = {}
    band_specs = [("TOP3_L30_35", "CTRL_30_a", "CTRL_30_b")]
    if "TOP3_L24_35" in groups:
        band_specs.append(("TOP3_L24_35", "CTRL_24_a", "CTRL_24_b"))
    for gnm, ca_k, cb_k in band_specs:
        ci_ref = c10_report[gnm]["cinc_A3"]["c10_init_x"]
        for ck in ("lk2_py_nr", "lk2_pr_nr", "s2a_py_nr", "s2a_pr_nr", "s3a_py_nr", "s3a_pr_nr"):
            verdicts[f"{gnm}|{ck}"] = decide_8b_portrait_verdict(
                c10_report[gnm][ck]["c10_right"], c10_report[gnm][ck]["c10_wrong"],
                c10_report[ca_k][ck]["c10_right"], c10_report[ca_k][ck]["c10_wrong"],
                c10_report[cb_k][ck]["c10_right"], c10_report[cb_k][ck]["c10_wrong"],
                ci_ref,
            )
        # Pooled disjoint lk2 (py_nr + pr_nr)
        verdicts[f"{gnm}|lk2_pooled_nr"] = decide_8b_portrait_verdict(
            0.5 * (c10_report[gnm]["lk2_py_nr"]["c10_right"] + c10_report[gnm]["lk2_pr_nr"]["c10_right"]),
            0.5 * (c10_report[gnm]["lk2_py_nr"]["c10_wrong"] + c10_report[gnm]["lk2_pr_nr"]["c10_wrong"]),
            0.5 * (c10_report[ca_k]["lk2_py_nr"]["c10_right"] + c10_report[ca_k]["lk2_pr_nr"]["c10_right"]),
            0.5 * (c10_report[ca_k]["lk2_py_nr"]["c10_wrong"] + c10_report[ca_k]["lk2_pr_nr"]["c10_wrong"]),
            0.5 * (c10_report[cb_k]["lk2_py_nr"]["c10_right"] + c10_report[cb_k]["lk2_pr_nr"]["c10_right"]),
            0.5 * (c10_report[cb_k]["lk2_py_nr"]["c10_wrong"] + c10_report[cb_k]["lk2_pr_nr"]["c10_wrong"]),
            ci_ref,
        )

    # Stage 3: Zeroing d_acc (all_pos, fp32 read-out, bs=16, ceiling labeled >= 0.95)
    print("[STAGE 3] Zeroing top-3 & controls (sdpa, exact fp32 read-out)...", flush=True)
    z_ids: list[list[int]] = []
    z_ans: list[int] = []
    z_sl: dict[str, list[int]] = {}

    def _addz(names: list[str], seq: list[int], at: int) -> None:
        idx = len(z_ids); z_ids.append(seq); z_ans.append(at)
        for nm in names:
            z_sl.setdefault(nm, []).append(idx)

    for k in ("s2a_py_nr", "s2a_pr_nr", "s3a_py_nr", "s3a_pr_nr"):
        for seq, v in zip(lk_sets[k]["ids"], lk_sets[k]["vn"]):
            _addz([k], seq, d10_tids[int(v)])
    for x in ev["lk2_fresh"]:
        rc = "r" if x["is_recent"] else "nr"
        _addz(["lk2_fresh:all_1280", f"lk2_fresh:{x['layout']}:{rc}"], tok.encode(x["prompt"], add_special_tokens=True), d10_tids[int(x["ans_val"])])
    for k in ("cinc_A3", "cinc_A2", "cinc_B"):
        for seq, v in zip(ci_sets[k]["ids"], ci_sets[k]["va"]):
            _addz([k], seq, d10_tids[int(v)])
    for v in ("V1", "V2"):
        for x in ev["scope_eval"][v]["A"]:
            p_nc = p1_mod.strip_scope_comment_py(x["prompt"])
            _addz([f"scope:{v}:py_nc"], tok.encode(p_nc, add_special_tokens=True), d10_tids[int(x["ans_str"])])

    z_order = sorted(range(len(z_ids)), key=lambda i: len(z_ids[i]))
    z_ans_np = np.array(z_ans, dtype=np.int64)
    # Chunked fp32 read-out to stay well under 24 GB VRAM (W_lm is [151936, 4096] bf16 = 1.24 GB; avoid keeping full fp32 copy!)
    def eval_zero(hs: tuple[tuple[int, int], ...] | None) -> dict[str, float]:
        hks = []
        if hs:
            by_l: dict[int, list[int]] = {}
            for li, hi in hs:
                by_l.setdefault(li, []).append(hi)
            for li, hlist in by_l.items():
                def _mk(hl: list[int]):
                    def _pre(_m, args):
                        z = args[0].clone()
                        for hh in hl:
                            z[:, :, hh * HEAD_DIM : (hh + 1) * HEAD_DIM] = 0.0
                        return (z,) + args[1:]
                    return _pre
                hks.append(layers[li].self_attn.o_proj.register_forward_pre_hook(_mk(hlist)))
        preds = np.empty(len(z_ids), dtype=np.int64)
        V = W_lm.shape[0]
        try:
            with torch.inference_mode():
                for b0 in range(0, len(z_order), 16):
                    bidxs = z_order[b0 : b0 + 16]; B = len(bidxs)
                    inp, am, last = make_right_padded([z_ids[i] for i in bidxs], pad_id, dev)
                    hr = lm(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state[torch.arange(B, device=dev), last, :].float()
                    best_v = torch.full((B,), -1e30, dtype=torch.float32, device=dev)
                    best_i = torch.zeros(B, dtype=torch.long, device=dev)
                    for v0 in range(0, V, 32768):
                        v1 = min(V, v0 + 32768)
                        lg = hr @ W_lm[v0:v1].float().T
                        mv, mi = lg.max(dim=-1)
                        upd = mv > best_v
                        best_v = torch.where(upd, mv, best_v)
                        best_i = torch.where(upd, mi + v0, best_i)
                    top1 = best_i.cpu().numpy()
                    for bi, ii in enumerate(bidxs):
                        preds[ii] = int(top1[bi])
        finally:
            for hk in hks:
                hk.remove()
        return {sn: round(float((preds[idxs] == z_ans_np[idxs]).mean()), 5) for sn, idxs in sorted(z_sl.items())}

    base_acc = eval_zero(None)
    zero_acc = {}
    zero_dacc = {}
    for gnm, ghs in groups.items():
        za = eval_zero(ghs)
        zero_acc[gnm] = za
        zero_dacc[gnm] = {
            sn: {
                "base_acc": base_acc[sn],
                "zero_acc": za[sn],
                "d_acc": round(za[sn] - base_acc[sn], 5),
                "status": "untestable_at_ceiling" if base_acc[sn] >= CEILING_BAR else "testable",
            }
            for sn in sorted(z_sl.keys())
        }
        print(
            f"  [ZERO {gnm:12s}] lk2_all={za['lk2_fresh:all_1280']-base_acc['lk2_fresh:all_1280']:+.4f} "
            f"kv_nr={za['lk2_fresh:kv_log:nr']-base_acc['lk2_fresh:kv_log:nr']:+.4f} "
            f"tbl_nr={za['lk2_fresh:table_rows:nr']-base_acc['lk2_fresh:table_rows:nr']:+.4f} "
            f"pr2a={za['s2a_pr_nr']-base_acc['s2a_pr_nr']:+.4f} "
            f"cIncA3={za['cinc_A3']-base_acc['cinc_A3']:+.4f} (base={base_acc['cinc_A3']:.4f})",
            flush=True,
        )

    del model, lm, layers, norm, lm_head, W_lm, W_d10_f
    gc.collect()
    torch.cuda.empty_cache()

    rep = {
        "status": "OK",
        "experiment": "TRAIN_THE_DAMPERS_STEP4_HEALTHY_DAMPER_PORTRAIT_8B",
        "authority_ref": "Author Note 2026-12-06 ~21:25 PT Step 4 (HEALTHY DAMPER PORTRAIT).",
        "model": f"Qwen/Qwen3-8B-Base@{REV_Q8B}",
        "lineage_note": LINEAGE_NOTE,
        "fp32_readout_note": FP32_NOTE,
        "self_repair_note": SELF_REPAIR_NOTE,
        "open_book_disclaimer": "OPEN-BOOK SCORES ONLY. Exploratory, zero paper/ edits.",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "startup_bf16_parity_max_abs_diff": round(par_bf16, 6),
        "seed_ctrl": SEED_CTRL_8B,
        "ceiling_threshold": CEILING_BAR,
        "choosers_8b": fmt_h(CHOOSERS_8B),
        "groups": {k: fmt_h(v) for k, v in groups.items()},
        "top3_identical_across_bands": bool(top3_30 == top3_24),
        "top12_L30_L35": ranked_30_35[:12],
        "top12_L24_L35_excl_choosers": ranked_24_35[:12],
        "primary_verdict": verdicts["TOP3_L30_35|lk2_pooled_nr"],
        "verdicts": verdicts,
        "c10_by_group": c10_report,
        "eager_attn_by_cell": attn_report,
        "base_acc": base_acc,
        "zero_dacc_with_ceiling": zero_dacc,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    Path(args.out).write_text(json.dumps(rep, indent=2) + "\n")
    print(f"[WROTE] {Path(args.out).name} sha={sha256_file(Path(args.out))} ({rep['elapsed_sec']}s)", flush=True)
    print(f"  >>> VERDICTS: { {k: v['label'] for k, v in verdicts.items()} }", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument("--hf-hub", type=str, default=str(default_hf_hub()))
    ap.add_argument("--out", type=str, default=str(OUT_JSON))
    args = ap.parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
