#!/usr/bin/env python3
"""WHO CARRIES IT — Item-matched attention-head output patching on 2A twin pairs.

Authority: AUTHOR'S NOTE (2026-12-07 ~07:00 PT) Item 2 (forward-only, Qwen3-0.6B-Base).
- Reuses exact 160 twin pairs from Item 2A (KEY OR QUERY, SEED_2A = 20261321,
  prompts_sha256 = 47b92c3ea108e217e0541906ebcabda65fe2e8bb9e1d394f4481e312536f8770).
- Replaces attention-head outputs via pre-hook on self_attn.o_proj (bias=None asserted,
  so slicing z[:, pos, h*hd:(h+1)*hd] is exact head-output replacement) using donor's
  item-matched unpatched activations (never means).
- Primary position: answer_pos only ([40] prose <-> [31] code).
- Companion position: every question-line position (q_all_7: [34..40] <-> [25..31]);
  also checks exact-token tail q_6_after_the ([35..40] <-> [26..31]) for bands.
- Bands: L9-L12, L13-L16, L17-L18, L9-L18 (plus diagnostic L13-L18, L0-L8, L0-L18, L17, L18).
- Single heads: all 96 heads in L13-L18 alone (both directions, both answer_pos & q_all_7),
  ranked by primary target delta (tie-break signed margin delta, then L19H5 target attn),
  plus companion margin-only ranking. Evaluates top_4, top_8, early_4={L17H1,L17H2,L18H1,L18H2},
  and prior_2={L13H7,L14H12}.
- Controls: same-wording twins (same_q_diff_dist & diff_all_names); 5 random sets of 4 and
  5 random sets of 8 heads from L13-L18 (disjoint seed SEED_WCI_RAND = 20261323).
- Reference anchors: Item 2A L18 answer-position residual swaps (+0.91875 p->c, +0.87500 c->p).

Exploratory, forward-only, zero paper/ edits, zero raw text stored in JSON.
Single-token accuracy uses the fp32 read-out, which matches fp64 on 400 of 400 items;
the bf16 read-out matches on 379 (bs=32).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_key_or_query_cuda as kq_mod  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REV_Q06 = kq_mod.REV_Q06
SEED_2A = kq_mod.SEED_2A
N_PAIRS = kq_mod.N_PAIRS
EXPECTED_2A_PROMPTS_SHA = "47b92c3ea108e217e0541906ebcabda65fe2e8bb9e1d394f4481e312536f8770"

# Strictly disjoint new seed (>= 20261323; 20261322 reserved for Item 2C bootstrap)
SEED_WCI_RAND = 20261323
N_RAND_SETS = 5
BATCH_SIZE = 32

V4_DIR = SCRIPT_DIR.parent / "v4_reasoning_unlock"
OUT_JSON = V4_DIR / "exploratory_who_carries_it_report.json"

EARLY_4: tuple[tuple[int, int], ...] = ((17, 1), (17, 2), (18, 1), (18, 2))
PRIOR_2: tuple[tuple[int, int], ...] = ((13, 7), (14, 12))
SPOTLIGHT_HEADS: tuple[tuple[int, int], ...] = EARLY_4 + PRIOR_2
SINGLE_LAYERS = tuple(range(13, 19))  # L13..L18 (96 heads)
ALL_HEADS_L13_18: list[tuple[int, int]] = [(li, hi) for li in SINGLE_LAYERS for hi in range(16)]

BANDS: dict[str, list[int]] = {
    "L9-L12": list(range(9, 13)),
    "L13-L16": list(range(13, 17)),
    "L17-L18": [17, 18],
    "L9-L18": list(range(9, 19)),
    # Diagnostic companions
    "L13-L18": list(range(13, 19)),
    "L0-L8": list(range(0, 9)),
    "L0-L18": list(range(0, 19)),
    "L17": [17],
    "L18": [18],
}

REF_2A_L18_P2C = 0.91875
REF_2A_L18_C2P = 0.87500

FP32_NOTE = (
    "Single-token accuracy uses the fp32 read-out, which matches fp64 on 400 of 400 items; "
    "the bf16 read-out matches on 379 (bs=32)."
)
OPEN_BOOK_NOTE = (
    "OPEN-BOOK SCORES ONLY: closed-context single-token accuracy on the 160 Item 2A twin pairs. "
    "A twin swap also carries item-specific content, not only a format flag."
)
REFEREE_PRED = "HEADS_CARRY_IT; at least half of the band effect comes from L17-L18; SPREAD."


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fmt_h(li: int, hi: int) -> str:
    return f"L{li}H{hi}"


def sample_random_head_sets(seed: int, n_sets: int = N_RAND_SETS) -> dict[str, list[list[tuple[int, int]]]]:
    rng = random.Random(seed)
    r4 = [sorted(rng.sample(ALL_HEADS_L13_18, 4)) for _ in range(n_sets)]
    r8 = [sorted(rng.sample(ALL_HEADS_L13_18, 8)) for _ in range(n_sets)]
    return {"rand_4": r4, "rand_8": r8}


def decide_who_carries_verdict(
    d_band_l9_18: float,
    d_band_l17_18: float,
    d_top4: float,
    d_top8: float,
    ref_l18_swap: float,
) -> dict[str, Any]:
    if d_band_l9_18 >= 0.60:
        band_label = "HEADS_CARRY_IT"
        sub_label = "FEW_HEADS" if (d_top4 >= 0.60 * d_band_l9_18) else "SPREAD"
        combined = f"{band_label}|{sub_label}"
    elif d_band_l9_18 < 0.20:
        band_label = "NOT_AT_THIS_POSITION"
        sub_label = None
        combined = band_label
    else:
        band_label = "PARTIAL"
        sub_label = "FEW_HEADS" if (d_top4 >= 0.60 * d_band_l9_18) else "SPREAD"
        combined = f"{band_label}|{sub_label}"

    share_top4 = (d_top4 / d_band_l9_18) if abs(d_band_l9_18) > 1e-9 else None
    share_top8 = (d_top8 / d_band_l9_18) if abs(d_band_l9_18) > 1e-9 else None
    share_l17_18 = (d_band_l17_18 / d_band_l9_18) if abs(d_band_l9_18) > 1e-9 else None
    ratio_vs_2a = (d_band_l9_18 / ref_l18_swap) if abs(ref_l18_swap) > 1e-9 else None

    return {
        "band_label": band_label,
        "spread_label": sub_label,
        "combined_label": combined,
        "d_band_L9_L18": round(float(d_band_l9_18), 5),
        "d_band_L17_L18": round(float(d_band_l17_18), 5),
        "d_top4": round(float(d_top4), 5),
        "d_top8": round(float(d_top8), 5),
        "share_top4_of_band": round(float(share_top4), 5) if share_top4 is not None else None,
        "share_top8_of_band": round(float(share_top8), 5) if share_top8 is not None else None,
        "share_L17_L18_of_band": round(float(share_l17_18), 5) if share_l17_18 is not None else None,
        "ref_2a_L18_ans_swap": round(float(ref_l18_swap), 5),
        "ratio_band_vs_2a_L18_swap": round(float(ratio_vs_2a), 5) if ratio_vs_2a is not None else None,
        "worse_diagnostic": bool(d_band_l9_18 < -0.05),
        "referee_prediction": REFEREE_PRED,
        "referee_prediction_checks": {
            "heads_carry_it": bool(band_label == "HEADS_CARRY_IT"),
            "l17_l18_at_least_half_band": bool(d_band_l9_18 > 0 and d_band_l17_18 >= 0.50 * d_band_l9_18),
            "spread": bool(band_label == "HEADS_CARRY_IT" and sub_label == "SPREAD"),
        },
    }


def mode_self_test() -> None:
    rs = sample_random_head_sets(SEED_WCI_RAND, N_RAND_SETS)
    assert len(rs["rand_4"]) == 5 and all(len(s) == 4 and len(set(s)) == 4 for s in rs["rand_4"])
    assert len(rs["rand_8"]) == 5 and all(len(s) == 8 and len(set(s)) == 8 for s in rs["rand_8"])
    assert all(13 <= l <= 18 and 0 <= h < 16 for s in rs["rand_4"] + rs["rand_8"] for l, h in s)

    v1 = decide_who_carries_verdict(0.80, 0.50, 0.30, 0.55, REF_2A_L18_P2C)
    assert v1["band_label"] == "HEADS_CARRY_IT" and v1["spread_label"] == "SPREAD"
    assert all(v1["referee_prediction_checks"].values())

    v2 = decide_who_carries_verdict(0.80, 0.30, 0.48, 0.65, REF_2A_L18_P2C)
    assert v2["band_label"] == "HEADS_CARRY_IT" and v2["spread_label"] == "FEW_HEADS"
    assert v2["referee_prediction_checks"]["l17_l18_at_least_half_band"] is False

    v3 = decide_who_carries_verdict(0.15, 0.05, 0.02, 0.04, REF_2A_L18_P2C)
    assert v3["band_label"] == "NOT_AT_THIS_POSITION" and v3["spread_label"] is None

    v4 = decide_who_carries_verdict(0.45, 0.25, 0.10, 0.20, REF_2A_L18_P2C)
    assert v4["band_label"] == "PARTIAL" and v4["spread_label"] == "SPREAD"

    v5 = decide_who_carries_verdict(-0.10, 0.0, 0.0, 0.0, REF_2A_L18_P2C)
    assert v5["worse_diagnostic"] is True

    ps = kq_mod.generate_pairs(SEED_2A, N_PAIRS)
    assert len(ps) == 160
    print("SELF_TEST_PASS")


def mode_run(args: argparse.Namespace) -> None:
    t0 = time.time()
    import torch
    from transformers import AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    script_sha = sha256_file(Path(__file__).resolve())
    kq_sha = sha256_file(Path(kq_mod.__file__).resolve())

    hf_hub = Path(args.hf_hub)
    snap = hf_hub / "models--Qwen--Qwen3-0.6B-Base" / "snapshots" / REV_Q06
    assert snap.exists(), f"Missing snapshot: {snap}"
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    d10_tids = [int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    d10_set = set(d10_tids)

    pairs = kq_mod.generate_pairs(SEED_2A, N_PAIRS)
    pr_ids, cd_ids = [], []
    pr_sd_ids, cd_sd_ids = [], []
    pr_da_ids, cd_da_ids = [], []
    vn_arr = np.array([int(x["vn"]) for x in pairs], dtype=np.int64)
    vf_arr = np.array([int(x["vf"]) for x in pairs], dtype=np.int64)
    ph = hashlib.sha256()

    for x in pairs:
        pp = kq_mod.render_prose(x["q"], x["n1"], x["n2"], x["vf"], x["vd1"], x["vd2"], x["vn"], x["vr"])
        pc = kq_mod.render_code(x["q"], x["n1"], x["n2"], x["vf"], x["vd1"], x["vd2"], x["vn"], x["vr"])
        ph.update((pp + "\0" + pc + "\n").encode("utf-8"))
        ip = tok.encode(pp, add_special_tokens=True)
        ic = tok.encode(pc, add_special_tokens=True)
        assert len(ip) == 41 and len(ic) == 32
        # Verify tail 6 question tokens (35..40 vs 26..31) are identical IDs
        assert ip[35:41] == ic[26:32], (ip[34:41], ic[25:32])
        pr_ids.append(ip)
        cd_ids.append(ic)
        pr_sd_ids.append(tok.encode(kq_mod.render_prose(x["q"], x["n1_alt"], x["n2_alt"], x["vf"], x["vd1"], x["vd2"], x["vn"], x["vr"]), add_special_tokens=True))
        cd_sd_ids.append(tok.encode(kq_mod.render_code(x["q"], x["n1_alt"], x["n2_alt"], x["vf"], x["vd1"], x["vd2"], x["vn"], x["vr"]), add_special_tokens=True))
        pr_da_ids.append(tok.encode(kq_mod.render_prose(x["q_alt"], x["n1_alt"], x["n2_alt"], x["vf"], x["vd1"], x["vd2"], x["vn"], x["vr"]), add_special_tokens=True))
        cd_da_ids.append(tok.encode(kq_mod.render_code(x["q_alt"], x["n1_alt"], x["n2_alt"], x["vf"], x["vd1"], x["vd2"], x["vn"], x["vr"]), add_special_tokens=True))

    prompts_sha = ph.hexdigest()
    assert prompts_sha == EXPECTED_2A_PROMPTS_SHA, f"2A prompt hash mismatch: {prompts_sha}"
    q_first_tok_same = (pr_ids[0][34] == cd_ids[0][25])
    print(
        f"[DATA OK] n={N_PAIRS} sha={prompts_sha[:16]}... "
        f"q_tail6_identical=True q_tok0_identical={q_first_tok_same}",
        flush=True,
    )

    model, lm, layers, norm, lm_head, _ = gc_mod.load_base_model(snap, "qwen3")
    del norm
    model.eval()
    # Shared model.config in transformers 5.13.1 — set eager globally to capture exact L19H5 attn
    model.config._attn_implementation = "eager"
    lm.config._attn_implementation = "eager"
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    W_lm_f = W_lm.float()
    d10_t = torch.tensor(d10_tids, dtype=torch.long, device=dev)
    W_d10_f = W_lm_f.index_select(0, d10_t)
    hd = int(layers[18].self_attn.head_dim)
    assert hd == 128
    for li in range(19):
        assert layers[li].self_attn.o_proj.bias is None, f"Unexpected bias at L{li}"

    # Fixed-length tensors [160, L] — zero padding!
    t_pr = torch.tensor(pr_ids, dtype=torch.long, device=dev)
    t_cd = torch.tensor(cd_ids, dtype=torch.long, device=dev)
    t_pr_sd = torch.tensor(pr_sd_ids, dtype=torch.long, device=dev)
    t_cd_sd = torch.tensor(cd_sd_ids, dtype=torch.long, device=dev)
    t_pr_da = torch.tensor(pr_da_ids, dtype=torch.long, device=dev)
    t_cd_da = torch.tensor(cd_da_ids, dtype=torch.long, device=dev)

    # Value positions of newest (stmt 3) and first (stmt 0) for L19H5 attention lookup
    POS_NEW_PR = kq_mod.PROSE_ROLES["value"][3]  # 24
    POS_FST_PR = kq_mod.PROSE_ROLES["value"][0]  # 4
    POS_NEW_CD = kq_mod.CODE_ROLES["value"][3]   # 18
    POS_FST_CD = kq_mod.CODE_ROLES["value"][0]   # 3

    POS_Q7_PR = list(range(34, 41))
    POS_Q7_CD = list(range(25, 32))
    POS_Q6_PR = list(range(35, 41))
    POS_Q6_CD = list(range(26, 32))

    # Startup exact bf16 parity check
    with torch.inference_mode():
        rl = model(input_ids=t_cd[:4], use_cache=False).logits[:, -1, :]
        hl = lm(input_ids=t_cd[:4], use_cache=False).last_hidden_state[:, -1, :]
        ml = hl @ W_lm.T
        bf16_max = float((rl - ml).abs().max().item())
        assert bf16_max < 1e-3, f"Startup parity fail: {bf16_max}"
    print(f"[STARTUP PARITY OK] bf16_max={bf16_max:.6f}", flush=True)

    # Capture donor pre-o_proj activations z[L0..L18] on q_all_7 ([160, 7, 16, 128] bf16 on GPU ~ 38 MB each)
    # and L18 output residual at answer_pos ([160, 1024] bf16) for exact 2A anchor check!
    def capture_donor_cache(inp_t: Any, q7_pos: list[int]) -> tuple[dict[int, Any], Any]:
        z_cache = {li: torch.empty((N_PAIRS, 7, 16, hd), dtype=torch.bfloat16, device=dev) for li in range(19)}
        h18_ans = torch.empty((N_PAIRS, 1024), dtype=torch.bfloat16, device=dev)
        q7_t = torch.tensor(q7_pos, dtype=torch.long, device=dev)
        ans_idx = q7_pos[-1]
        b_slice = [0, 0]
        hks = []
        for li in range(19):
            def _mk_cap(layer_idx: int):
                def _pre(_m: Any, args: tuple[Any, ...]) -> None:
                    z = args[0]  # [B, L, 2048]
                    B = z.shape[0]
                    z_cache[layer_idx][b_slice[0]:b_slice[1]] = z[:, q7_t, :].view(B, 7, 16, hd).detach()
                return _pre
            hks.append(layers[li].self_attn.o_proj.register_forward_pre_hook(_mk_cap(li)))

        def _cap_h18(_m: Any, _a: Any, out: Any) -> None:
            hs = out[0] if isinstance(out, tuple) else out
            h18_ans[b_slice[0]:b_slice[1]] = hs[:, ans_idx, :].detach()
        hks.append(layers[18].register_forward_hook(_cap_h18))

        try:
            with torch.inference_mode():
                for b0 in range(0, N_PAIRS, BATCH_SIZE):
                    b1 = min(b0 + BATCH_SIZE, N_PAIRS)
                    b_slice[0], b_slice[1] = b0, b1
                    _ = lm(input_ids=inp_t[b0:b1], use_cache=False)
        finally:
            for hk in hks:
                hk.remove()
        return z_cache, h18_ans

    def eval_recipient(
        rec_t: Any,
        pos_new: int,
        pos_fst: int,
        rec_q7: list[int],
        donor_z: dict[int, Any] | None = None,
        heads_by_layer: dict[int, list[int]] | None = None,
        q_local_idxs: list[int] | None = None,
        donor_h18_ans: Any | None = None,
        base_ref: dict[str, float] | None = None,
        ref_2a_swap: float | None = None,
        primary_key: str = "d_said_newest",
    ) -> dict[str, float]:
        preds = np.empty((N_PAIRS,), dtype=np.int64)
        margins = np.empty((N_PAIRS,), dtype=np.float64)
        h5_new = np.empty((N_PAIRS,), dtype=np.float64)
        h5_fst = np.empty((N_PAIRS,), dtype=np.float64)
        b_slice = [0, 0]
        hks = []

        if donor_z is not None and heads_by_layer and q_local_idxs:
            r_pos_list = [rec_q7[j] for j in q_local_idxs]
            if len(r_pos_list) == 1:
                rp0 = r_pos_list[0]
                ql0 = q_local_idxs[0]
                for li, hlist in heads_by_layer.items():
                    if len(hlist) == 16:
                        def _mk_all1(lidx: int):
                            def _pre(_m: Any, args: tuple[Any, ...]) -> tuple[Any, ...]:
                                z = args[0].clone()
                                z[:, rp0, :] = donor_z[lidx][b_slice[0]:b_slice[1], ql0, :, :].reshape(z.shape[0], -1)
                                return (z,) + args[1:]
                            return _pre
                        hks.append(layers[li].self_attn.o_proj.register_forward_pre_hook(_mk_all1(li)))
                    else:
                        h_tuple = tuple(hlist)
                        def _mk_sub1(lidx: int, ht: tuple[int, ...]):
                            def _pre(_m: Any, args: tuple[Any, ...]) -> tuple[Any, ...]:
                                z = args[0].clone()
                                dz = donor_z[lidx][b_slice[0]:b_slice[1], ql0, :, :]
                                for hh in ht:
                                    z[:, rp0, hh * hd : (hh + 1) * hd] = dz[:, hh, :]
                                return (z,) + args[1:]
                            return _pre
                        hks.append(layers[li].self_attn.o_proj.register_forward_pre_hook(_mk_sub1(li, h_tuple)))
            else:
                r_pos_t = torch.tensor(r_pos_list, dtype=torch.long, device=dev)
                ql_t = torch.tensor(q_local_idxs, dtype=torch.long, device=dev)
                klen = len(r_pos_list)
                for li, hlist in heads_by_layer.items():
                    if len(hlist) == 16:
                        def _mk_allk(lidx: int):
                            def _pre(_m: Any, args: tuple[Any, ...]) -> tuple[Any, ...]:
                                z = args[0].clone()
                                z[:, r_pos_t, :] = donor_z[lidx][b_slice[0]:b_slice[1]][:, ql_t, :, :].reshape(z.shape[0], klen, -1)
                                return (z,) + args[1:]
                            return _pre
                        hks.append(layers[li].self_attn.o_proj.register_forward_pre_hook(_mk_allk(li)))
                    else:
                        h_tuple = tuple(hlist)
                        def _mk_subk(lidx: int, ht: tuple[int, ...]):
                            def _pre(_m: Any, args: tuple[Any, ...]) -> tuple[Any, ...]:
                                z = args[0].clone()
                                dz = donor_z[lidx][b_slice[0]:b_slice[1]][:, ql_t, :, :]
                                for hh in ht:
                                    z[:, r_pos_t, hh * hd : (hh + 1) * hd] = dz[:, :, hh, :]
                                return (z,) + args[1:]
                            return _pre
                        hks.append(layers[li].self_attn.o_proj.register_forward_pre_hook(_mk_subk(li, h_tuple)))

        if donor_h18_ans is not None:
            ans_idx = rec_q7[-1]
            def _sw_h18(_m: Any, _a: Any, out: Any) -> Any:
                if isinstance(out, tuple):
                    hs = out[0].clone()
                    hs[:, ans_idx, :] = donor_h18_ans[b_slice[0]:b_slice[1]]
                    return (hs,) + out[1:]
                hs = out.clone()
                hs[:, ans_idx, :] = donor_h18_ans[b_slice[0]:b_slice[1]]
                return hs
            hks.append(layers[18].register_forward_hook(_sw_h18))

        def _cap_l19(_m: Any, _a: Any, ret: Any) -> None:
            aw = ret[1]  # [B, 16, L, L]
            a5 = aw[:, 5, -1, :].float()
            h5_new[b_slice[0]:b_slice[1]] = a5[:, pos_new].cpu().numpy()
            h5_fst[b_slice[0]:b_slice[1]] = a5[:, pos_fst].cpu().numpy()

        hks.append(layers[19].self_attn.register_forward_hook(_cap_l19))

        try:
            with torch.inference_mode():
                for b0 in range(0, N_PAIRS, BATCH_SIZE):
                    b1 = min(b0 + BATCH_SIZE, N_PAIRS)
                    b_slice[0], b_slice[1] = b0, b1
                    hout = lm(input_ids=rec_t[b0:b1], use_cache=False, output_attentions=True).last_hidden_state
                    hr = hout[:, -1, :].float()
                    lg_full = hr @ W_lm_f.T
                    preds[b0:b1] = lg_full.argmax(dim=-1).cpu().numpy()
                    lg10 = (hr @ W_d10_f.T).cpu().numpy()
                    ar = np.arange(b1 - b0)
                    margins[b0:b1] = lg10[ar, vn_arr[b0:b1]] - lg10[ar, vf_arr[b0:b1]]
        finally:
            for hk in hks:
                hk.remove()

        vn_tids = np.array([d10_tids[v] for v in vn_arr], dtype=np.int64)
        vf_tids = np.array([d10_tids[v] for v in vf_arr], dtype=np.int64)
        is_n = (preds == vn_tids)
        is_f = (preds == vf_tids)
        is_dig = np.array([int(p) in d10_set for p in preds], dtype=bool)
        sn = float(is_n.mean())
        sf = float(is_f.mean())
        nd = float((~is_dig).mean())
        so = float((is_dig & (~is_n) & (~is_f)).mean())
        mg = float(margins.mean())
        an_m = float(h5_new.mean())
        af_m = float(h5_fst.mean())
        rec: dict[str, float] = {
            "said_newest": round(sn, 5),
            "said_first": round(sf, 5),
            "said_other": round(so, 5),
            "non_digit": round(nd, 5),
            "margin_new_minus_first": round(mg, 5),
            "L19H5_att_newest": round(an_m, 5),
            "L19H5_att_first": round(af_m, 5),
            "L19H5_att_other": round(max(0.0, 1.0 - an_m - af_m), 5),
        }
        if base_ref is not None:
            dsn = sn - base_ref["said_newest"]
            dsf = sf - base_ref["said_first"]
            dmg = mg - base_ref["margin_new_minus_first"]
            rec["d_said_newest"] = round(dsn, 5)
            rec["d_said_first"] = round(dsf, 5)
            rec["d_margin"] = round(dmg, 5)
            rec["d_L19H5_att_newest"] = round(an_m - base_ref["L19H5_att_newest"], 5)
            rec["d_L19H5_att_first"] = round(af_m - base_ref["L19H5_att_first"], 5)
            if ref_2a_swap is not None and abs(ref_2a_swap) > 1e-9:
                pval = dsn if primary_key == "d_said_newest" else dsf
                rec["ratio_vs_2a_L18_swap"] = round(pval / ref_2a_swap, 5)
        return rec

    print("[CACHE] Capturing item-matched unpatched z[L0..L18] for prose/code + same-wording twins...", flush=True)
    z_pr, h18_pr = capture_donor_cache(t_pr, POS_Q7_PR)
    z_cd, h18_cd = capture_donor_cache(t_cd, POS_Q7_CD)
    z_pr_sd, _ = capture_donor_cache(t_pr_sd, POS_Q7_PR)
    z_cd_sd, _ = capture_donor_cache(t_cd_sd, POS_Q7_CD)
    z_pr_da, _ = capture_donor_cache(t_pr_da, POS_Q7_PR)
    z_cd_da, _ = capture_donor_cache(t_cd_da, POS_Q7_CD)

    # Baselines & exact 2A anchor reproduction + self-identity hook check
    base_cd = eval_recipient(t_cd, POS_NEW_CD, POS_FST_CD, POS_Q7_CD)
    base_pr = eval_recipient(t_pr, POS_NEW_PR, POS_FST_PR, POS_Q7_PR)
    assert abs(base_cd["said_newest"] - 0.04375) < 1e-6, base_cd
    assert abs(base_pr["said_newest"] - 1.00000) < 1e-6, base_pr

    id_cd = eval_recipient(
        t_cd, POS_NEW_CD, POS_FST_CD, POS_Q7_CD,
        donor_z=z_cd, heads_by_layer={li: list(range(16)) for li in range(19)},
        q_local_idxs=list(range(7)), base_ref=base_cd,
    )
    assert id_cd["d_said_newest"] == 0.0 and abs(id_cd["d_margin"]) < 1e-5, id_cd

    anc_p2c = eval_recipient(
        t_cd, POS_NEW_CD, POS_FST_CD, POS_Q7_CD,
        donor_h18_ans=h18_pr, base_ref=base_cd, ref_2a_swap=REF_2A_L18_P2C, primary_key="d_said_newest",
    )
    anc_c2p = eval_recipient(
        t_pr, POS_NEW_PR, POS_FST_PR, POS_Q7_PR,
        donor_h18_ans=h18_cd, base_ref=base_pr, ref_2a_swap=REF_2A_L18_C2P, primary_key="d_said_first",
    )
    assert abs(anc_p2c["d_said_newest"] - REF_2A_L18_P2C) < 1e-6, anc_p2c
    assert abs(anc_c2p["d_said_first"] - REF_2A_L18_C2P) < 1e-6, anc_c2p
    print(
        f"[2A ANCHOR & SELF-ID OK] p->c L18={anc_p2c['d_said_newest']:+.5f} "
        f"c->p L18={anc_c2p['d_said_first']:+.5f} self_id_dmg={id_cd['d_margin']:.6f}",
        flush=True,
    )

    def to_hbl(hs: list[tuple[int, int]] | tuple[tuple[int, int], ...]) -> dict[int, list[int]]:
        out: dict[int, list[int]] = {}
        for li, hi in hs:
            out.setdefault(li, []).append(hi)
        return out

    rand_sets = sample_random_head_sets(SEED_WCI_RAND, N_RAND_SETS)

    dir_specs = {
        "prose_into_code": {
            "rec_t": t_cd, "pos_new": POS_NEW_CD, "pos_fst": POS_FST_CD, "rec_q7": POS_Q7_CD,
            "donor_z": z_pr, "base": base_cd, "ref_2a": REF_2A_L18_P2C,
            "pkey": "d_said_newest", "mg_sign": 1.0, "att_key": "d_L19H5_att_newest",
            "ctrl_sd_z": z_cd_sd, "ctrl_da_z": z_cd_da,
        },
        "code_into_prose": {
            "rec_t": t_pr, "pos_new": POS_NEW_PR, "pos_fst": POS_FST_PR, "rec_q7": POS_Q7_PR,
            "donor_z": z_cd, "base": base_pr, "ref_2a": REF_2A_L18_C2P,
            "pkey": "d_said_first", "mg_sign": -1.0, "att_key": "d_L19H5_att_first",
            "ctrl_sd_z": z_pr_sd, "ctrl_da_z": z_pr_da,
        },
    }

    pos_specs = {
        "answer_pos": [6],
        "question_all_7": [0, 1, 2, 3, 4, 5, 6],
    }

    results: dict[str, Any] = {}
    verdicts: dict[str, Any] = {}
    q6_band_check: dict[str, Any] = {}

    for pos_name, q_idxs in pos_specs.items():
        results[pos_name] = {}
        verdicts[pos_name] = {}
        for dname, ds in dir_specs.items():
            td = time.time()
            pkey = ds["pkey"]
            mg_s = ds["mg_sign"]
            akey = ds["att_key"]

            # 1. Bands
            band_res: dict[str, Any] = {}
            for bnm, blist in BANDS.items():
                hbl = {li: list(range(16)) for li in blist}
                band_res[bnm] = eval_recipient(
                    ds["rec_t"], ds["pos_new"], ds["pos_fst"], ds["rec_q7"],
                    donor_z=ds["donor_z"], heads_by_layer=hbl, q_local_idxs=q_idxs,
                    base_ref=ds["base"], ref_2a_swap=ds["ref_2a"], primary_key=pkey,
                )

            # 2. All 96 single heads in L13..L18
            single_res: dict[str, Any] = {}
            for li, hi in ALL_HEADS_L13_18:
                single_res[fmt_h(li, hi)] = eval_recipient(
                    ds["rec_t"], ds["pos_new"], ds["pos_fst"], ds["rec_q7"],
                    donor_z=ds["donor_z"], heads_by_layer={li: [hi]}, q_local_idxs=q_idxs,
                    base_ref=ds["base"], ref_2a_swap=ds["ref_2a"], primary_key=pkey,
                )

            # Rank by primary binary delta (tie-break signed d_margin, then target L19H5 attn)
            ranked_primary = sorted(
                ALL_HEADS_L13_18,
                key=lambda lh: (
                    single_res[fmt_h(*lh)][pkey],
                    mg_s * single_res[fmt_h(*lh)]["d_margin"],
                    single_res[fmt_h(*lh)][akey],
                ),
                reverse=True,
            )
            ranked_margin = sorted(
                ALL_HEADS_L13_18,
                key=lambda lh: (
                    mg_s * single_res[fmt_h(*lh)]["d_margin"],
                    single_res[fmt_h(*lh)][pkey],
                    single_res[fmt_h(*lh)][akey],
                ),
                reverse=True,
            )

            rank_p_map = {fmt_h(*lh): idx + 1 for idx, lh in enumerate(ranked_primary)}
            rank_m_map = {fmt_h(*lh): idx + 1 for idx, lh in enumerate(ranked_margin)}

            top4_p = ranked_primary[:4]
            top8_p = ranked_primary[:8]
            top4_m = ranked_margin[:4]
            top8_m = ranked_margin[:8]

            # 3. Group patches: top4, top8 (primary + margin companion), early_4, prior_2
            group_defs = {
                "top_4": top4_p,
                "top_8": top8_p,
                "top_4_by_margin": top4_m,
                "top_8_by_margin": top8_m,
                "early_4": list(EARLY_4),
                "prior_2_L13H7_L14H12": list(PRIOR_2),
            }
            group_res: dict[str, Any] = {}
            for gnm, ghs in group_defs.items():
                r_g = eval_recipient(
                    ds["rec_t"], ds["pos_new"], ds["pos_fst"], ds["rec_q7"],
                    donor_z=ds["donor_z"], heads_by_layer=to_hbl(ghs), q_local_idxs=q_idxs,
                    base_ref=ds["base"], ref_2a_swap=ds["ref_2a"], primary_key=pkey,
                )
                r_g_out: dict[str, Any] = {"heads": [fmt_h(*lh) for lh in ghs], **r_g}
                group_res[gnm] = r_g_out

            # 4. Random 4 & 8 controls (5 sets each from L13..L18)
            rand_ctrl_res: dict[str, Any] = {}
            for rk in ("rand_4", "rand_8"):
                set_rows = []
                for si, shs in enumerate(rand_sets[rk]):
                    rr = eval_recipient(
                        ds["rec_t"], ds["pos_new"], ds["pos_fst"], ds["rec_q7"],
                        donor_z=ds["donor_z"], heads_by_layer=to_hbl(shs), q_local_idxs=q_idxs,
                        base_ref=ds["base"], ref_2a_swap=ds["ref_2a"], primary_key=pkey,
                    )
                    set_rows.append({"set_idx": si, "heads": [fmt_h(*lh) for lh in shs], **rr})
                pvals = [r[pkey] for r in set_rows]
                mvals = [r["d_margin"] for r in set_rows]
                rand_ctrl_res[rk] = {
                    "mean_primary": round(float(np.mean(pvals)), 5),
                    "min_primary": round(float(np.min(pvals)), 5),
                    "max_primary": round(float(np.max(pvals)), 5),
                    "mean_d_margin": round(float(np.mean(mvals)), 5),
                    "sets": set_rows,
                }

            # 5. Same-wording twin controls (bands + top4 + top8)
            sw_ctrl: dict[str, Any] = {}
            for cnm, cz in (("same_q_diff_dist", ds["ctrl_sd_z"]), ("diff_all_names", ds["ctrl_da_z"])):
                sub_c: dict[str, Any] = {}
                for bnm in ("L9-L12", "L13-L16", "L17-L18", "L9-L18", "L13-L18"):
                    sub_c[bnm] = eval_recipient(
                        ds["rec_t"], ds["pos_new"], ds["pos_fst"], ds["rec_q7"],
                        donor_z=cz, heads_by_layer={li: list(range(16)) for li in BANDS[bnm]},
                        q_local_idxs=q_idxs, base_ref=ds["base"], ref_2a_swap=ds["ref_2a"], primary_key=pkey,
                    )
                for gnm in ("top_4", "top_8"):
                    sub_c[gnm] = eval_recipient(
                        ds["rec_t"], ds["pos_new"], ds["pos_fst"], ds["rec_q7"],
                        donor_z=cz, heads_by_layer=to_hbl(group_defs[gnm]),
                        q_local_idxs=q_idxs, base_ref=ds["base"], ref_2a_swap=ds["ref_2a"], primary_key=pkey,
                    )
                sw_ctrl[cnm] = sub_c

            spotlight = {
                fmt_h(*lh): {
                    "rank_primary_of_96": rank_p_map[fmt_h(*lh)],
                    "rank_margin_of_96": rank_m_map[fmt_h(*lh)],
                    **single_res[fmt_h(*lh)],
                }
                for lh in SPOTLIGHT_HEADS
            }

            vd = decide_who_carries_verdict(
                band_res["L9-L18"][pkey],
                band_res["L17-L18"][pkey],
                group_res["top_4"][pkey],
                group_res["top_8"][pkey],
                ds["ref_2a"],
            )
            verdicts[pos_name][dname] = vd

            results[pos_name][dname] = {
                "primary_metric": pkey,
                "bands": band_res,
                "groups": group_res,
                "top_12_primary": [
                    {"rank": i + 1, "head": fmt_h(*lh), **single_res[fmt_h(*lh)]}
                    for i, lh in enumerate(ranked_primary[:12])
                ],
                "top_12_by_margin": [
                    {"rank": i + 1, "head": fmt_h(*lh), **single_res[fmt_h(*lh)]}
                    for i, lh in enumerate(ranked_margin[:12])
                ],
                "spotlight_early4_and_prior2": spotlight,
                "all_96_single_heads_L13_L18": single_res,
                "controls_random_heads": rand_ctrl_res,
                "controls_same_wording_twin": sw_ctrl,
            }

            print(
                f"[{pos_name:14s} | {dname:15s}] {vd['combined_label']:22s} | "
                f"L9-12={band_res['L9-L12'][pkey]:+.4f} L13-16={band_res['L13-L16'][pkey]:+.4f} "
                f"L17-18={band_res['L17-L18'][pkey]:+.4f} L9-18={band_res['L9-L18'][pkey]:+.4f} "
                f"top4={group_res['top_4'][pkey]:+.4f} top8={group_res['top_8'][pkey]:+.4f} "
                f"r4max={rand_ctrl_res['rand_4']['max_primary']:+.4f} ({time.time()-td:.1f}s)",
                flush=True,
            )

    # Extra quick sanity check: exact-identical 6-token question tail (excludes ' The' vs 'The')
    for dname, ds in dir_specs.items():
        q6_band_check[dname] = {
            bnm: eval_recipient(
                ds["rec_t"], ds["pos_new"], ds["pos_fst"], ds["rec_q7"],
                donor_z=ds["donor_z"], heads_by_layer={li: list(range(16)) for li in BANDS[bnm]},
                q_local_idxs=[1, 2, 3, 4, 5, 6],
                base_ref=ds["base"], ref_2a_swap=ds["ref_2a"], primary_key=ds["pkey"],
            )
            for bnm in ("L9-L12", "L13-L16", "L17-L18", "L9-L18", "L0-L18")
        }

    primary_v = verdicts["answer_pos"]["prose_into_code"]
    lead_note = (
        "Primary answer_pos band L9-L18 < +0.20 -> question_all_7 companion is reported as lead."
        if primary_v["band_label"] == "NOT_AT_THIS_POSITION"
        else "Primary answer_pos band L9-L18 >= +0.20."
    )

    report = {
        "status": "OK",
        "experiment": "WHO_CARRIES_IT",
        "authority_ref": "AUTHOR'S NOTE (2026-12-07 ~07:00 PT) Item 2",
        "model": f"Qwen/Qwen3-0.6B-Base@{REV_Q06}",
        "fp32_readout_note": FP32_NOTE,
        "open_book_disclaimer": OPEN_BOOK_NOTE,
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "reused_2a_script_sha256": kq_sha,
        "prompts_sha256": prompts_sha,
        "n_pairs": N_PAIRS,
        "seeds": {"SEED_2A": SEED_2A, "SEED_WCI_RAND": SEED_WCI_RAND},
        "batch_size": BATCH_SIZE,
        "startup_bf16_parity_max_abs_diff": bf16_max,
        "self_identity_patch_code_L0_L18_q7": id_cd,
        "question_line_positions": {
            "prose_q_all_7": POS_Q7_PR,
            "code_q_all_7": POS_Q7_CD,
            "prose_q_tail_6_exact_ids": POS_Q6_PR,
            "code_q_tail_6_exact_ids": POS_Q6_CD,
            "q_tok0_identical_id": q_first_tok_same,
            "note": "q_tok0 differs only in leading space (' The' after '.' vs 'The' after newline); tail 6 tokens [35..40] == [26..31] are identical IDs.",
        },
        "baselines": {"code_R3": base_cd, "prose_R0": base_pr},
        "ref_2a_L18_answer_pos_residual_swaps": {
            "prose_into_code": anc_p2c,
            "code_into_prose": anc_c2p,
        },
        "primary_verdict": primary_v,
        "lead_note": lead_note,
        "verdicts": verdicts,
        "random_head_sets_L13_L18": {
            rk: [[fmt_h(*lh) for lh in shs] for shs in slist]
            for rk, slist in rand_sets.items()
        },
        "results": results,
        "companion_q_tail_6_exact_ids_bands": q6_band_check,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    osha = sha256_file(out_path)
    print(
        f"[WROTE] {out_path.name} bytes={out_path.stat().st_size} "
        f"sha256={osha} elapsed={report['elapsed_sec']}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="WHO CARRIES IT (Qwen3-0.6B-Base)")
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument("--hf-hub", default=str(kq_mod.default_hf_hub()))
    ap.add_argument("--out-json", default=str(OUT_JSON))
    args = ap.parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
