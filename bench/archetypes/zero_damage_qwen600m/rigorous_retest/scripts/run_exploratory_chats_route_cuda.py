#!/usr/bin/env python3
"""Item 1 (2026-12-07 ~07:50 PT) — CHAT'S ROUTE (Qwen3-0.6B chat vs -Base).

Forward-only, raw prompts with NO chat template, exact same 160 Item 2A twins as bf0ef2fa
(SEED_2A = 20261321, prompts_sha256 = 47b92c3ea108e217e0541906ebcabda65fe2e8bb9e1d394f4481e312536f8770).
Strictly ONE model loaded on the GPU at a time (power rule b):
  Pass 1: Load Qwen3-0.6B (chat @ c1899de2), score Part (a), cache CPU head outputs u_chat[L0..L18]
          (exact post-o_proj residual outputs z_h @ W_O_chat_h^T in fp32/bf16, PLUS pre-o_proj z_chat
          companion and L18 residual output), then strictly unload GPU.
  Pass 2: Load Qwen3-0.6B-Base (@ da87bfb6), verify (a) -Base refs, cache u_base/z_base to CPU,
          run Part (b) chat -> -Base on code twin at answer_pos (both exact post-o_proj [PRIMARY]
          and pre-o_proj [companion]), then strictly unload GPU.
  Pass 3: Reload Qwen3-0.6B (chat), run Part (c) -Base -> chat on code twin at answer_pos
          (exact post-o_proj [PRIMARY] + pre-o_proj companion + prose twin check), unload GPU.

Why post-o_proj is primary: chat and -Base have distinct W_O matrices (rel_l2 = 0.120 in 2D),
so replacing a head's residual-stream output vector means o_proj_out += (u_donor[h] - u_rec[h])
(exact mathematical replacement of the head's output in the shared residual basis; o_proj.bias=None).
The pre-o_proj companion (z_donor mapped through recipient's W_O) is co-reported.

Registered readings (Part b, chat -> -Base, post-o_proj, code twin, answer_pos, d_said_newest):
  - DELIVERY_REPAIRED: d(L9-L18) >= +0.35, d(L0-L8) < +0.10, and mean(rand_4) < +0.10.
  - NOT_DELIVERY:      d(L9-L18) < +0.15.
  - MIXED:             otherwise.

Exploratory, forward-only, zero paper/ edits, zero raw text stored in JSON.
Single-token accuracy uses the fp32 read-out, which matches fp64 on 400 of 400 items;
the bf16 read-out matches on 379 (bs=32).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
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
import run_exploratory_key_or_query_cuda as kq_mod  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REV_BASE = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
REV_CHAT = "c1899de289a04d12100db370d81485cdf75e47ca"
SEED_2A = kq_mod.SEED_2A
N_PAIRS = kq_mod.N_PAIRS
EXPECTED_2A_SHA = "47b92c3ea108e217e0541906ebcabda65fe2e8bb9e1d394f4481e312536f8770"
BATCH_SIZE = 32
HD = 128
D_MODEL = 1024

V4_DIR = SCRIPT_DIR.parent / "v4_reasoning_unlock"
OUT_JSON = V4_DIR / "exploratory_chats_route_report.json"
WCI_JSON = V4_DIR / "exploratory_who_carries_it_report.json"

# Fixed from bf0ef2fa (called "relay heads", never choosers or dampers per lock 2a)
RELAY_4: tuple[tuple[int, int], ...] = ((17, 1), (16, 0), (18, 7), (17, 9))
TOP_8: tuple[tuple[int, int], ...] = (
    (17, 1), (16, 0), (18, 7), (17, 9),
    (15, 11), (15, 1), (17, 0), (16, 4),
)
RAND_4_SETS: tuple[tuple[tuple[int, int], ...], ...] = (
    ((13, 3), (14, 7), (16, 4), (17, 0)),
    ((13, 10), (15, 12), (16, 0), (17, 15)),
    ((14, 3), (14, 12), (15, 7), (17, 2)),
    ((14, 0), (15, 2), (15, 14), (17, 9)),
    ((14, 0), (14, 13), (17, 10), (18, 13)),
)

BANDS: dict[str, list[int]] = {
    "L9-L18": list(range(9, 19)),
    "L13-L16": list(range(13, 17)),
    "L17-L18": [17, 18],
    "L0-L8": list(range(0, 9)),
    # Diagnostic companions
    "L9-L12": list(range(9, 13)),
    "L13-L18": list(range(13, 19)),
    "L0-L18": list(range(0, 19)),
}

FP32_NOTE = (
    "Single-token accuracy uses the fp32 read-out, which matches fp64 on 400 of 400 items; "
    "the bf16 read-out matches on 379 (bs=32)."
)
OPEN_BOOK_NOTE = (
    "OPEN-BOOK SCORES ONLY: raw prompts with NO chat template on the 160 Item 2A matched twins."
)
REFEREE_PRED = (
    "(a) in chat on code, L19H5 >= 0.35 on newest; "
    "(b) band L9-L18 >= +0.30 and 4 relay heads < half of band; "
    "(c) -Base -> chat L9-L18 drops chat said-newest by >= 0.30. "
    "So DELIVERY_REPAIRED or MIXED."
)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fmt_h(li: int, hi: int) -> str:
    return f"L{li}H{hi}"


def decide_chats_route_verdict(
    d_l9_18: float,
    d_l0_8: float,
    d_rand4_mean: float,
    d_relay4: float,
    chat_code_h5_new: float,
    rev_d_l9_18: float,
) -> dict[str, Any]:
    if d_l9_18 < 0.15:
        label = "NOT_DELIVERY"
    elif d_l9_18 >= 0.35 and d_l0_8 < 0.10 and d_rand4_mean < 0.10:
        label = "DELIVERY_REPAIRED"
    else:
        label = "MIXED"
    relay_frac = (d_relay4 / d_l9_18) if abs(d_l9_18) > 1e-9 else None
    return {
        "label": label,
        "b_d_L9_L18": round(float(d_l9_18), 5),
        "b_d_L0_L8": round(float(d_l0_8), 5),
        "b_d_rand4_mean": round(float(d_rand4_mean), 5),
        "b_d_relay4": round(float(d_relay4), 5),
        "b_relay4_share_of_band": round(float(relay_frac), 5) if relay_frac is not None else None,
        "a_chat_code_L19H5_newest": round(float(chat_code_h5_new), 5),
        "c_rev_d_L9_L18": round(float(rev_d_l9_18), 5),
        "worse_diagnostic": bool(d_l9_18 < -0.05),
        "referee_prediction": REFEREE_PRED,
        "referee_prediction_checks": {
            "a_chat_h5_newest_ge_035": bool(chat_code_h5_new >= 0.35),
            "b_band_ge_030": bool(d_l9_18 >= 0.30),
            "b_relay4_under_half_band": bool(d_l9_18 > 0 and d_relay4 < 0.50 * d_l9_18),
            "c_rev_drop_ge_030": bool(rev_d_l9_18 <= -0.30),
            "label_repaired_or_mixed": bool(label in ("DELIVERY_REPAIRED", "MIXED")),
        },
    }


def mode_self_test() -> None:
    v1 = decide_chats_route_verdict(0.45, 0.02, 0.05, 0.15, 0.40, -0.35)
    assert v1["label"] == "DELIVERY_REPAIRED" and all(v1["referee_prediction_checks"].values())
    # Control band fails -> MIXED
    v2 = decide_chats_route_verdict(0.45, 0.12, 0.05, 0.15, 0.40, -0.35)
    assert v2["label"] == "MIXED"
    # Rand4 mean fails -> MIXED
    v3 = decide_chats_route_verdict(0.45, 0.02, 0.10, 0.15, 0.40, -0.35)
    assert v3["label"] == "MIXED"
    # Middle zone 0.15..0.35 -> MIXED
    v4 = decide_chats_route_verdict(0.25, 0.0, 0.0, 0.05, 0.30, -0.10)
    assert v4["label"] == "MIXED"
    # Below 0.15 -> NOT_DELIVERY
    v5 = decide_chats_route_verdict(0.14, 0.0, 0.0, 0.02, 0.20, -0.05)
    assert v5["label"] == "NOT_DELIVERY"
    if WCI_JSON.exists():
        w = json.loads(WCI_JSON.read_text())
        assert w["results"]["answer_pos"]["prose_into_code"]["groups"]["top_4"]["heads"] == [fmt_h(*h) for h in RELAY_4]
        assert w["results"]["answer_pos"]["prose_into_code"]["groups"]["top_8"]["heads"] == [fmt_h(*h) for h in TOP_8]
        assert w["random_head_sets_L13_L18"]["rand_4"] == [[fmt_h(*h) for h in s] for s in RAND_4_SETS]
    print("SELF_TEST_PASS")


def mode_run(args: argparse.Namespace) -> None:
    t0 = time.time()
    import torch
    from transformers import AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    script_sha = sha256_file(Path(__file__).resolve())
    hf_hub = Path(args.hf_hub)
    snap_base = hf_hub / "models--Qwen--Qwen3-0.6B-Base" / "snapshots" / REV_BASE
    snap_chat = hf_hub / "models--Qwen--Qwen3-0.6B" / "snapshots" / REV_CHAT
    assert snap_base.exists() and snap_chat.exists()

    tok_b = AutoTokenizer.from_pretrained(str(snap_base), local_files_only=True)
    tok_c = AutoTokenizer.from_pretrained(str(snap_chat), local_files_only=True)
    d10_tids = [int(tok_b.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    assert d10_tids == [int(tok_c.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    d10_set = set(d10_tids)

    # Verify exact match to bf0ef2fa fixed heads
    wci_ref = json.loads(WCI_JSON.read_text())
    assert wci_ref["results"]["answer_pos"]["prose_into_code"]["groups"]["top_4"]["heads"] == [fmt_h(*h) for h in RELAY_4]
    assert wci_ref["results"]["answer_pos"]["prose_into_code"]["groups"]["top_8"]["heads"] == [fmt_h(*h) for h in TOP_8]
    assert wci_ref["random_head_sets_L13_L18"]["rand_4"] == [[fmt_h(*h) for h in s] for s in RAND_4_SETS]

    pairs = kq_mod.generate_pairs(SEED_2A, N_PAIRS)
    pr_ids, cd_ids = [], []
    vn_arr = np.array([int(x["vn"]) for x in pairs], dtype=np.int64)
    vf_arr = np.array([int(x["vf"]) for x in pairs], dtype=np.int64)
    ph = hashlib.sha256()
    for x in pairs:
        pp = kq_mod.render_prose(x["q"], x["n1"], x["n2"], x["vf"], x["vd1"], x["vd2"], x["vn"], x["vr"])
        pc = kq_mod.render_code(x["q"], x["n1"], x["n2"], x["vf"], x["vd1"], x["vd2"], x["vn"], x["vr"])
        ph.update((pp + "\0" + pc + "\n").encode("utf-8"))
        ip = tok_b.encode(pp, add_special_tokens=True)
        ic = tok_b.encode(pc, add_special_tokens=True)
        assert ip == tok_c.encode(pp, add_special_tokens=True)
        assert ic == tok_c.encode(pc, add_special_tokens=True)
        assert len(ip) == 41 and len(ic) == 32
        pr_ids.append(ip); cd_ids.append(ic)
    prompts_sha = ph.hexdigest()
    assert prompts_sha == EXPECTED_2A_SHA, prompts_sha
    print(f"[DATA OK] n={N_PAIRS} 2A_sha={prompts_sha[:16]}... exact tokenizer parity OK", flush=True)

    POS_NEW_PR = kq_mod.PROSE_ROLES["value"][3]  # 24
    POS_FST_PR = kq_mod.PROSE_ROLES["value"][0]  # 4
    POS_NEW_CD = kq_mod.CODE_ROLES["value"][3]   # 18
    POS_FST_CD = kq_mod.CODE_ROLES["value"][0]   # 3

    vn_tids = np.array([d10_tids[v] for v in vn_arr], dtype=np.int64)
    vf_tids = np.array([d10_tids[v] for v in vf_arr], dtype=np.int64)

    def load_one(snap: Path, tag: str):
        model, lm, layers, norm, lm_head, _ = gc_mod.load_base_model(snap, "qwen3")
        del norm
        model.eval()
        model.config._attn_implementation = "eager"
        lm.config._attn_implementation = "eager"
        dev = lm_head.weight.device
        W_lm = lm_head.weight.detach()
        W_lm_f = W_lm.float()
        W_d10_f = W_lm_f.index_select(0, torch.tensor(d10_tids, dtype=torch.long, device=dev))
        for li in range(19):
            assert layers[li].self_attn.o_proj.bias is None
        tc4 = torch.tensor(cd_ids[:4], dtype=torch.long, device=dev)
        with torch.inference_mode():
            rl = model(input_ids=tc4, use_cache=False).logits[:, -1, :]
            hl = lm(input_ids=tc4, use_cache=False).last_hidden_state[:, -1, :]
            bm = float((rl - hl @ W_lm.T).abs().max().item())
            assert bm < 1e-3, (tag, bm)
        print(f"  [LOADED {tag}] startup bf16_max={bm:.6f}", flush=True)
        return model, lm, layers, lm_head, W_lm, W_lm_f, W_d10_f, dev, bm

    def unload_one(*objs):
        for o in objs:
            del o
        gc.collect()
        torch.cuda.empty_cache()

    def eval_and_optionally_capture(
        lm: Any, layers: Any, W_lm_f: Any, W_d10_f: Any, dev: Any,
        ids_list: list[list[int]], pos_new: int, pos_fst: int,
        capture: bool = False,
        patch_mode: str | None = None,  # "post_o" | "pre_o" | "h18_res"
        donor_cache_cpu: dict[str, Any] | None = None,
        heads: list[tuple[int, int]] | tuple[tuple[int, int], ...] | None = None,
        base_ref: dict[str, float] | None = None,
    ) -> tuple[dict[str, float], dict[str, Any] | None]:
        inp_t = torch.tensor(ids_list, dtype=torch.long, device=dev)
        preds = np.empty((N_PAIRS,), dtype=np.int64)
        margins = np.empty((N_PAIRS,), dtype=np.float64)
        h5_n = np.empty((N_PAIRS,), dtype=np.float64)
        h5_f = np.empty((N_PAIRS,), dtype=np.float64)
        h4_n = np.empty((N_PAIRS,), dtype=np.float64)
        h4_f = np.empty((N_PAIRS,), dtype=np.float64)
        b_sl = [0, 0]
        hks = []

        cap_out = None
        if capture:
            z_cpu = {li: torch.empty((N_PAIRS, 16, HD), dtype=torch.bfloat16) for li in range(19)}
            u_cpu = {li: torch.empty((N_PAIRS, 16, D_MODEL), dtype=torch.bfloat16) for li in range(19)}
            h18_cpu = torch.empty((N_PAIRS, D_MODEL), dtype=torch.bfloat16)
            for li in range(19):
                wo_t = layers[li].self_attn.o_proj.weight.detach().float().view(D_MODEL, 16, HD)
                def _mk_cap(lidx: int, w_view: Any):
                    def _pre(_m: Any, args: tuple[Any, ...]) -> None:
                        zt = args[0][:, -1, :].view(args[0].shape[0], 16, HD)
                        z_cpu[lidx][b_sl[0]:b_sl[1]] = zt.detach().cpu()
                        # u_h = z_h @ W_O_h^T -> [B, 16, 1024]
                        ut = torch.einsum("bhe,khe->bhk", zt.float(), w_view).to(torch.bfloat16)
                        u_cpu[lidx][b_sl[0]:b_sl[1]] = ut.detach().cpu()
                    return _pre
                hks.append(layers[li].self_attn.o_proj.register_forward_pre_hook(_mk_cap(li, wo_t)))

            def _cap_h18(_m: Any, _a: Any, out: Any) -> None:
                hs = out[0] if isinstance(out, tuple) else out
                h18_cpu[b_sl[0]:b_sl[1]] = hs[:, -1, :].detach().cpu()
            hks.append(layers[18].register_forward_hook(_cap_h18))
            cap_out = {"z": z_cpu, "u": u_cpu, "h18": h18_cpu}

        if patch_mode == "post_o" and donor_cache_cpu is not None and heads:
            hbl: dict[int, list[int]] = {}
            for li, hi in heads:
                hbl.setdefault(li, []).append(hi)
            for li, hlist in hbl.items():
                h_idx_t = torch.tensor(hlist, dtype=torch.long, device=dev)
                wo_sub = layers[li].self_attn.o_proj.weight.detach().float().view(D_MODEL, 16, HD)[:, h_idx_t, :]
                don_u_sum = donor_cache_cpu["u"][li][:, hlist, :].float().sum(dim=1).to(dev)  # [160, 1024]
                if len(hlist) == 16:
                    def _mk_all_post(du: Any):
                        def _post(_m: Any, _args: tuple[Any, ...], out: Any) -> Any:
                            o = out.clone()
                            o[:, -1, :] = du[b_sl[0]:b_sl[1]].to(o.dtype)
                            return o
                        return _post
                    hks.append(layers[li].self_attn.o_proj.register_forward_hook(_mk_all_post(don_u_sum)))
                else:
                    def _mk_sub_post(h_t: Any, ws: Any, du: Any):
                        def _post(_m: Any, args: tuple[Any, ...], out: Any) -> Any:
                            zt = args[0][:, -1, :].view(args[0].shape[0], 16, HD)[:, h_t, :].float()
                            rec_u_sum = torch.einsum("bhe,khe->bk", zt, ws)
                            o = out.clone()
                            o[:, -1, :] = (o[:, -1, :].float() + (du[b_sl[0]:b_sl[1]] - rec_u_sum)).to(o.dtype)
                            return o
                        return _post
                    hks.append(layers[li].self_attn.o_proj.register_forward_hook(_mk_sub_post(h_idx_t, wo_sub, don_u_sum)))

        elif patch_mode == "pre_o" and donor_cache_cpu is not None and heads:
            hbl = {}
            for li, hi in heads:
                hbl.setdefault(li, []).append(hi)
            for li, hlist in hbl.items():
                ht = tuple(hlist)
                dz_dev = donor_cache_cpu["z"][li].to(dev)
                def _mk_pre(h_tup: tuple[int, ...], dz: Any):
                    def _pre(_m: Any, args: tuple[Any, ...]) -> tuple[Any, ...]:
                        z = args[0].clone()
                        sl = dz[b_sl[0]:b_sl[1]]
                        for hh in h_tup:
                            z[:, -1, hh * HD : (hh + 1) * HD] = sl[:, hh, :]
                        return (z,) + args[1:]
                    return _pre
                hks.append(layers[li].self_attn.o_proj.register_forward_pre_hook(_mk_pre(ht, dz_dev)))

        elif patch_mode == "h18_res" and donor_cache_cpu is not None:
            dh_dev = donor_cache_cpu["h18"].to(dev)
            def _sw(_m: Any, _a: Any, out: Any) -> Any:
                if isinstance(out, tuple):
                    hs = out[0].clone()
                    hs[:, -1, :] = dh_dev[b_sl[0]:b_sl[1]]
                    return (hs,) + out[1:]
                hs = out.clone()
                hs[:, -1, :] = dh_dev[b_sl[0]:b_sl[1]]
                return hs
            hks.append(layers[18].register_forward_hook(_sw))

        def _cap_l19(_m: Any, _a: Any, ret: Any) -> None:
            aw = ret[1][:, :, -1, :].float()  # [B, 16, L]
            h5_n[b_sl[0]:b_sl[1]] = aw[:, 5, pos_new].cpu().numpy()
            h5_f[b_sl[0]:b_sl[1]] = aw[:, 5, pos_fst].cpu().numpy()
            h4_n[b_sl[0]:b_sl[1]] = aw[:, 4, pos_new].cpu().numpy()
            h4_f[b_sl[0]:b_sl[1]] = aw[:, 4, pos_fst].cpu().numpy()
        hks.append(layers[19].self_attn.register_forward_hook(_cap_l19))

        try:
            with torch.inference_mode():
                for b0 in range(0, N_PAIRS, BATCH_SIZE):
                    b1 = min(b0 + BATCH_SIZE, N_PAIRS)
                    b_sl[0], b_sl[1] = b0, b1
                    hout = lm(input_ids=inp_t[b0:b1], use_cache=False, output_attentions=True).last_hidden_state
                    hr = hout[:, -1, :].float()
                    preds[b0:b1] = (hr @ W_lm_f.T).argmax(dim=-1).cpu().numpy()
                    lg10 = (hr @ W_d10_f.T).cpu().numpy()
                    ar = np.arange(b1 - b0)
                    margins[b0:b1] = lg10[ar, vn_arr[b0:b1]] - lg10[ar, vf_arr[b0:b1]]
        finally:
            for hk in hks:
                hk.remove()
        del inp_t

        is_n = (preds == vn_tids)
        is_f = (preds == vf_tids)
        is_dig = np.array([int(p) in d10_set for p in preds], dtype=bool)
        sn = float(is_n.mean())
        sf = float(is_f.mean())
        nd = float((~is_dig).mean())
        so = float((is_dig & (~is_n) & (~is_f)).mean())
        mg = float(margins.mean())
        a5n, a5f = float(h5_n.mean()), float(h5_f.mean())
        a4n, a4f = float(h4_n.mean()), float(h4_f.mean())
        rec: dict[str, float] = {
            "said_newest": round(sn, 5),
            "said_first": round(sf, 5),
            "said_other": round(so, 5),
            "non_digit": round(nd, 5),
            "margin_new_minus_first": round(mg, 5),
            "L19H5_newest": round(a5n, 5),
            "L19H5_first": round(a5f, 5),
            "L19H5_other": round(max(0.0, 1.0 - a5n - a5f), 5),
            "L19H4_newest": round(a4n, 5),
            "L19H4_first": round(a4f, 5),
            "L19H4_other": round(max(0.0, 1.0 - a4n - a4f), 5),
        }
        if base_ref is not None:
            rec["d_said_newest"] = round(sn - base_ref["said_newest"], 5)
            rec["d_said_first"] = round(sf - base_ref["said_first"], 5)
            rec["d_margin"] = round(mg - base_ref["margin_new_minus_first"], 5)
            rec["d_L19H5_newest"] = round(a5n - base_ref["L19H5_newest"], 5)
            rec["d_L19H5_first"] = round(a5f - base_ref["L19H5_first"], 5)
            rec["d_L19H4_newest"] = round(a4n - base_ref["L19H4_newest"], 5)
        return rec, cap_out

    def run_patch_battery(
        lm: Any, layers: Any, W_lm_f: Any, W_d10_f: Any, dev: Any,
        ids_list: list[list[int]], pos_new: int, pos_fst: int,
        donor_cpu: dict[str, Any], base_ref: dict[str, float],
        mode: str,
    ) -> dict[str, Any]:
        bands_out = {}
        for bnm, blist in BANDS.items():
            hs = [(li, hi) for li in blist for hi in range(16)]
            r, _ = eval_and_optionally_capture(lm, layers, W_lm_f, W_d10_f, dev, ids_list, pos_new, pos_fst, False, mode, donor_cpu, hs, base_ref)
            bands_out[bnm] = r
        r_rel4, _ = eval_and_optionally_capture(lm, layers, W_lm_f, W_d10_f, dev, ids_list, pos_new, pos_fst, False, mode, donor_cpu, RELAY_4, base_ref)
        r_top8, _ = eval_and_optionally_capture(lm, layers, W_lm_f, W_d10_f, dev, ids_list, pos_new, pos_fst, False, mode, donor_cpu, TOP_8, base_ref)
        solo_rel = {}
        for h in RELAY_4:
            rs, _ = eval_and_optionally_capture(lm, layers, W_lm_f, W_d10_f, dev, ids_list, pos_new, pos_fst, False, mode, donor_cpu, [h], base_ref)
            solo_rel[fmt_h(*h)] = rs
        r4_rows = []
        for si, shs in enumerate(RAND_4_SETS):
            rr, _ = eval_and_optionally_capture(lm, layers, W_lm_f, W_d10_f, dev, ids_list, pos_new, pos_fst, False, mode, donor_cpu, shs, base_ref)
            r4_rows.append({"set_idx": si, "heads": [fmt_h(*h) for h in shs], **rr})
        dvals = [r["d_said_newest"] for r in r4_rows]
        return {
            "bands": bands_out,
            "relay_4": {"heads": [fmt_h(*h) for h in RELAY_4], **r_rel4},
            "top_8": {"heads": [fmt_h(*h) for h in TOP_8], **r_top8},
            "solo_relay_heads": solo_rel,
            "rand_4_summary": {
                "mean_d_said_newest": round(float(np.mean(dvals)), 5),
                "min_d_said_newest": round(float(np.min(dvals)), 5),
                "max_d_said_newest": round(float(np.max(dvals)), 5),
            },
            "rand_4_sets": r4_rows,
        }

    # =========================================================================
    # PASS 1: CHAT ON GPU (Part a + cache chat head outputs to CPU, unload!)
    # =========================================================================
    print("\n=== [PASS 1] Qwen3-0.6B (chat): Part (a) & CPU cache ===", flush=True)
    m, lm, layers, lmh, W_lm, W_lm_f, W_d10_f, dev, bm_chat1 = load_one(snap_chat, "chat_p1")
    chat_code_a, chat_cd_cpu = eval_and_optionally_capture(lm, layers, W_lm_f, W_d10_f, dev, cd_ids, POS_NEW_CD, POS_FST_CD, capture=True)
    chat_prose_a, chat_pr_cpu = eval_and_optionally_capture(lm, layers, W_lm_f, W_d10_f, dev, pr_ids, POS_NEW_PR, POS_FST_PR, capture=True)
    print(f"  [chat code ] sn={chat_code_a['said_newest']:.4f} sf={chat_code_a['said_first']:.4f} mg={chat_code_a['margin_new_minus_first']:+.3f} H5={chat_code_a['L19H5_newest']:.3f}/{chat_code_a['L19H5_first']:.3f}/{chat_code_a['L19H5_other']:.3f} H4={chat_code_a['L19H4_newest']:.3f}/{chat_code_a['L19H4_first']:.3f}/{chat_code_a['L19H4_other']:.3f}", flush=True)
    print(f"  [chat prose] sn={chat_prose_a['said_newest']:.4f} sf={chat_prose_a['said_first']:.4f} mg={chat_prose_a['margin_new_minus_first']:+.3f} H5={chat_prose_a['L19H5_newest']:.3f}/{chat_prose_a['L19H5_first']:.3f}/{chat_prose_a['L19H5_other']:.3f} H4={chat_prose_a['L19H4_newest']:.3f}/{chat_prose_a['L19H4_first']:.3f}/{chat_prose_a['L19H4_other']:.3f}", flush=True)
    del m, lm, layers, lmh, W_lm, W_lm_f, W_d10_f
    gc.collect(); torch.cuda.empty_cache()

    # =========================================================================
    # PASS 2: -BASE ON GPU (Part a ref + cache base outputs + Part b chat -> base)
    # =========================================================================
    print("\n=== [PASS 2] Qwen3-0.6B-Base: ref, CPU cache, & Part (b) chat -> -Base ===", flush=True)
    m, lm, layers, lmh, W_lm, W_lm_f, W_d10_f, dev, bm_base = load_one(snap_base, "base_p2")
    base_code_a, base_cd_cpu = eval_and_optionally_capture(lm, layers, W_lm_f, W_d10_f, dev, cd_ids, POS_NEW_CD, POS_FST_CD, capture=True)
    base_prose_a, base_pr_cpu = eval_and_optionally_capture(lm, layers, W_lm_f, W_d10_f, dev, pr_ids, POS_NEW_PR, POS_FST_PR, capture=True)
    assert abs(base_code_a["said_newest"] - 0.04375) < 1e-6, base_code_a
    assert abs(base_prose_a["said_newest"] - 1.00000) < 1e-6, base_prose_a
    print(f"  [base code ] sn={base_code_a['said_newest']:.4f} sf={base_code_a['said_first']:.4f} mg={base_code_a['margin_new_minus_first']:+.3f} H5={base_code_a['L19H5_newest']:.3f}/{base_code_a['L19H5_first']:.3f}/{base_code_a['L19H5_other']:.3f} H4={base_code_a['L19H4_newest']:.3f}/{base_code_a['L19H4_first']:.3f}/{base_code_a['L19H4_other']:.3f}", flush=True)
    print(f"  [base prose] sn={base_prose_a['said_newest']:.4f} sf={base_prose_a['said_first']:.4f} mg={base_prose_a['margin_new_minus_first']:+.3f} H5={base_prose_a['L19H5_newest']:.3f}/{base_prose_a['L19H5_first']:.3f}/{base_prose_a['L19H5_other']:.3f} H4={base_prose_a['L19H4_newest']:.3f}/{base_prose_a['L19H4_first']:.3f}/{base_prose_a['L19H4_other']:.3f}", flush=True)

    # Self-identity check for post_o and pre_o (base -> base)
    all19 = [(li, hi) for li in range(19) for hi in range(16)]
    id_post_b, _ = eval_and_optionally_capture(lm, layers, W_lm_f, W_d10_f, dev, cd_ids, POS_NEW_CD, POS_FST_CD, False, "post_o", base_cd_cpu, all19, base_code_a)
    id_post_sub, _ = eval_and_optionally_capture(lm, layers, W_lm_f, W_d10_f, dev, cd_ids, POS_NEW_CD, POS_FST_CD, False, "post_o", base_cd_cpu, RELAY_4, base_code_a)
    id_pre_b, _ = eval_and_optionally_capture(lm, layers, W_lm_f, W_d10_f, dev, cd_ids, POS_NEW_CD, POS_FST_CD, False, "pre_o", base_cd_cpu, all19, base_code_a)
    assert id_post_b["d_said_newest"] == 0.0 and abs(id_post_b["d_margin"]) < 0.02, id_post_b
    assert id_post_sub["d_said_newest"] == 0.0 and abs(id_post_sub["d_margin"]) < 0.01, id_post_sub
    assert id_pre_b["d_said_newest"] == 0.0 and abs(id_pre_b["d_margin"]) < 1e-5, id_pre_b
    print(f"  [SELF-ID OK] post_all dmg={id_post_b['d_margin']:+.5f} post_4 dmg={id_post_sub['d_margin']:+.5f} pre_all dmg={id_pre_b['d_margin']:+.6f}", flush=True)

    b_post = run_patch_battery(lm, layers, W_lm_f, W_d10_f, dev, cd_ids, POS_NEW_CD, POS_FST_CD, chat_cd_cpu, base_code_a, "post_o")
    b_pre = run_patch_battery(lm, layers, W_lm_f, W_d10_f, dev, cd_ids, POS_NEW_CD, POS_FST_CD, chat_cd_cpu, base_code_a, "pre_o")
    b_h18, _ = eval_and_optionally_capture(lm, layers, W_lm_f, W_d10_f, dev, cd_ids, POS_NEW_CD, POS_FST_CD, False, "h18_res", chat_cd_cpu, None, base_code_a)
    b_prose_l918, _ = eval_and_optionally_capture(lm, layers, W_lm_f, W_d10_f, dev, pr_ids, POS_NEW_PR, POS_FST_PR, False, "post_o", chat_pr_cpu, [(li, hi) for li in range(9, 19) for hi in range(16)], base_prose_a)

    print(
        f"  [b post_o] L9-18={b_post['bands']['L9-L18']['d_said_newest']:+.4f} "
        f"L13-16={b_post['bands']['L13-L16']['d_said_newest']:+.4f} "
        f"L17-18={b_post['bands']['L17-L18']['d_said_newest']:+.4f} "
        f"L0-8={b_post['bands']['L0-L8']['d_said_newest']:+.4f} "
        f"relay4={b_post['relay_4']['d_said_newest']:+.4f} "
        f"r4mean={b_post['rand_4_summary']['mean_d_said_newest']:+.4f} "
        f"h18_res={b_h18['d_said_newest']:+.4f}",
        flush=True,
    )
    print(
        f"  [b pre_o ] L9-18={b_pre['bands']['L9-L18']['d_said_newest']:+.4f} "
        f"L13-16={b_pre['bands']['L13-L16']['d_said_newest']:+.4f} "
        f"L17-18={b_pre['bands']['L17-L18']['d_said_newest']:+.4f} "
        f"L0-8={b_pre['bands']['L0-L8']['d_said_newest']:+.4f} "
        f"relay4={b_pre['relay_4']['d_said_newest']:+.4f} "
        f"r4mean={b_pre['rand_4_summary']['mean_d_said_newest']:+.4f}",
        flush=True,
    )
    del m, lm, layers, lmh, W_lm, W_lm_f, W_d10_f, chat_cd_cpu, chat_pr_cpu
    gc.collect(); torch.cuda.empty_cache()

    # =========================================================================
    # PASS 3: RELOAD CHAT ON GPU (Part c: -Base -> chat, strictly 1 model on GPU)
    # =========================================================================
    print("\n=== [PASS 3] Qwen3-0.6B (chat): Part (c) -Base -> chat ===", flush=True)
    m, lm, layers, lmh, W_lm, W_lm_f, W_d10_f, dev, bm_chat3 = load_one(snap_chat, "chat_p3")
    c_post = run_patch_battery(lm, layers, W_lm_f, W_d10_f, dev, cd_ids, POS_NEW_CD, POS_FST_CD, base_cd_cpu, chat_code_a, "post_o")
    c_pre = run_patch_battery(lm, layers, W_lm_f, W_d10_f, dev, cd_ids, POS_NEW_CD, POS_FST_CD, base_cd_cpu, chat_code_a, "pre_o")
    c_h18, _ = eval_and_optionally_capture(lm, layers, W_lm_f, W_d10_f, dev, cd_ids, POS_NEW_CD, POS_FST_CD, False, "h18_res", base_cd_cpu, None, chat_code_a)
    c_prose_l918, _ = eval_and_optionally_capture(lm, layers, W_lm_f, W_d10_f, dev, pr_ids, POS_NEW_PR, POS_FST_PR, False, "post_o", base_pr_cpu, [(li, hi) for li in range(9, 19) for hi in range(16)], chat_prose_a)

    print(
        f"  [c post_o] L9-18={c_post['bands']['L9-L18']['d_said_newest']:+.4f} (sn={c_post['bands']['L9-L18']['said_newest']:.4f}) "
        f"L13-16={c_post['bands']['L13-L16']['d_said_newest']:+.4f} "
        f"L17-18={c_post['bands']['L17-L18']['d_said_newest']:+.4f} "
        f"L0-8={c_post['bands']['L0-L8']['d_said_newest']:+.4f} "
        f"relay4={c_post['relay_4']['d_said_newest']:+.4f} "
        f"r4mean={c_post['rand_4_summary']['mean_d_said_newest']:+.4f} "
        f"h18_res={c_h18['d_said_newest']:+.4f}",
        flush=True,
    )
    print(
        f"  [c pre_o ] L9-18={c_pre['bands']['L9-L18']['d_said_newest']:+.4f} "
        f"L17-18={c_pre['bands']['L17-L18']['d_said_newest']:+.4f} "
        f"L0-8={c_pre['bands']['L0-L8']['d_said_newest']:+.4f} "
        f"relay4={c_pre['relay_4']['d_said_newest']:+.4f} "
        f"r4mean={c_pre['rand_4_summary']['mean_d_said_newest']:+.4f}",
        flush=True,
    )
    del m, lm, layers, lmh, W_lm, W_lm_f, W_d10_f, base_cd_cpu, base_pr_cpu
    gc.collect(); torch.cuda.empty_cache()

    v_post = decide_chats_route_verdict(
        b_post["bands"]["L9-L18"]["d_said_newest"],
        b_post["bands"]["L0-L8"]["d_said_newest"],
        b_post["rand_4_summary"]["mean_d_said_newest"],
        b_post["relay_4"]["d_said_newest"],
        chat_code_a["L19H5_newest"],
        c_post["bands"]["L9-L18"]["d_said_newest"],
    )
    v_pre = decide_chats_route_verdict(
        b_pre["bands"]["L9-L18"]["d_said_newest"],
        b_pre["bands"]["L0-L8"]["d_said_newest"],
        b_pre["rand_4_summary"]["mean_d_said_newest"],
        b_pre["relay_4"]["d_said_newest"],
        chat_code_a["L19H5_newest"],
        c_pre["bands"]["L9-L18"]["d_said_newest"],
    )
    print(f"\n>>> [ITEM 1 VERDICT post_o]: {v_post['label']} | pre_o companion: {v_pre['label']}", flush=True)

    report = {
        "status": "OK",
        "experiment": "CHATS_ROUTE",
        "authority_ref": "AUTHOR'S NOTE (2026-12-07 ~07:50 PT) Item 1",
        "models": {
            "base": f"Qwen/Qwen3-0.6B-Base@{REV_BASE}",
            "chat": f"Qwen/Qwen3-0.6B@{REV_CHAT}",
        },
        "raw_prompts_note": "Raw prompts with NO chat template, exact same 160 Item 2A twins as bf0ef2fa.",
        "patch_basis_note": "Primary uses exact post-o_proj head output replacement (u_donor - u_rec in shared residual space, since W_O differs between chat and -Base with rel_l2=0.120). Pre-o_proj z replacement is co-reported.",
        "fp32_readout_note": FP32_NOTE,
        "open_book_disclaimer": OPEN_BOOK_NOTE,
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "prompts_sha256": prompts_sha,
        "n_pairs": N_PAIRS,
        "startup_bf16_parity": {"chat_p1": bm_chat1, "base_p2": bm_base, "chat_p3": bm_chat3},
        "self_identity_base_to_base": {"post_o_all19": id_post_b, "post_o_relay4": id_post_sub, "pre_o_all19": id_pre_b},
        "primary_verdict_post_o": v_post,
        "companion_verdict_pre_o": v_pre,
        "part_a_unpatched_twins": {
            "chat_code": chat_code_a,
            "chat_prose": chat_prose_a,
            "base_code": base_code_a,
            "base_prose": base_prose_a,
        },
        "part_b_chat_into_base_code": {
            "post_o_primary": b_post,
            "pre_o_companion": b_pre,
            "full_L18_residual_swap": b_h18,
            "prose_twin_L9_L18_sanity_post_o": b_prose_l918,
        },
        "part_c_base_into_chat_code": {
            "post_o_primary": c_post,
            "pre_o_companion": c_pre,
            "full_L18_residual_swap": c_h18,
            "prose_twin_L9_L18_sanity_post_o": c_prose_l918,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    osha = sha256_file(out_p)
    print(f"[WROTE] {out_p.name} bytes={out_p.stat().st_size} sha256={osha} elapsed={report['elapsed_sec']}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="CHAT'S ROUTE (Qwen3-0.6B chat vs -Base)")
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
