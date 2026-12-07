#!/usr/bin/env python3
"""WHICH HEADS CARRY THE WORDING SIGNAL (~21:05 PT Item 4, Qwen3-0.6B-Base).

Forward-only on untouched Qwen/Qwen3-0.6B-Base @ da87bfb608c14b7cf20ba1ce41287e8de496c0cd.
For every head in L8..L18 (11 x 16 = 176 heads): on prose_ledger not_recent prompts,
replace that head's output at t_read with its mean output on python_assign not_recent
prompts (fitted on held-out lk2_fresh python_assign not_recent, n=160; companion s2a mean).
Scores said_first shift, logit margin shift, and L19H5 eager attention shift.

Reference: all 176 heads in L8..L18 patched together at t_read.
Evaluates:
  - early_group {L17H1, L17H2, L18H1, L18H2} (own row)
  - top4_all, top8_all, top4_no_early, top8_no_early (by d_said_first, tie-break d_margin;
    plus companions ranked by d_margin and by d_L19H5_att_first)
  - 5 random sets of size 4 and 5 random sets of size 8 from L8..L18 (SEED=20261318)
on BOTH discovery s2a:prose_ledger_nr (n=160) AND disjoint confirmation lk2_fresh:prose_ledger_nr (n=160).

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
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_boundary_cuda as bnd_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402
import run_exploratory_suppressors_cuda as sup_mod  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REV_Q06 = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
BAND_LAYERS = tuple(range(8, 19))  # L8..L18 inclusive (11 layers x 16 = 176 heads)
N_HEADS = 16
HEAD_DIM = 128
EARLY_GROUP: tuple[tuple[int, int], ...] = ((17, 1), (17, 2), (18, 1), (18, 2))
SEED_WHICH_HEADS = 20261318  # disjoint new seed

V4_DIR = SCRIPT_DIR.parent / "v4_reasoning_unlock"
OUT_JSON = V4_DIR / "exploratory_which_heads_wording_report.json"

FP32_NOTE = (
    "Single-token accuracy uses the fp32 read-out, which matches fp64 on 400 of 400 items; "
    "the bf16 read-out matches on 379 (bs=32)."
)
SELF_REPAIR_NOTE = (
    "Later heads can compensate (self-repair, McDougall et al. 2023), "
    "so single-head patching/ablation effects are lower bounds."
)


def default_hf_hub() -> Path:
    return Path.home() / ".cache" / "huggingface" / "hub"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def fmt_h(hs: tuple[tuple[int, int], ...] | list[tuple[int, int]]) -> list[str]:
    return [f"L{li}H{hi}" for li, hi in hs]


def decide_which_heads_verdict(
    ref_d_sf: float,
    early_d_sf: float,
    top8_all_d_sf: float,
    top8_no_early_d_sf: float,
    rand4_d_sf: list[float],
    rand8_d_sf: list[float],
) -> dict[str, Any]:
    """Registered ~21:05 PT Item 4 verdict (with explicit WORSE flag when ref < -0.05)."""
    r4_max = max(rand4_d_sf)
    r8_max = max(rand8_d_sf)
    if ref_d_sf < 0.10 - 1e-12:
        lbl = "WORSE" if ref_d_sf < -0.05 - 1e-12 else "UNTESTABLE"
    elif early_d_sf >= 0.50 * ref_d_sf - 1e-12 and early_d_sf > r4_max + 1e-12:
        lbl = "EARLY_GROUP_CARRIES_IT"
    elif top8_no_early_d_sf >= 0.50 * ref_d_sf - 1e-12 and top8_no_early_d_sf > r8_max + 1e-12:
        lbl = "A_FEW_OTHER_HEADS"
    elif max(top8_all_d_sf, top8_no_early_d_sf, r8_max) < 0.25 * ref_d_sf - 1e-12:
        lbl = "SPREAD_OUT"
    else:
        lbl = "MIXED"
    return {
        "label": lbl,
        "label_strict_untestable": "UNTESTABLE" if ref_d_sf < 0.10 - 1e-12 else lbl,
        "prediction": "SPREAD_OUT",
        "ref_d_said_first": round(ref_d_sf, 5),
        "early_d_said_first": round(early_d_sf, 5),
        "early_frac_of_ref": round(early_d_sf / ref_d_sf, 4) if abs(ref_d_sf) > 1e-9 else None,
        "top8_all_d_said_first": round(top8_all_d_sf, 5),
        "top8_all_frac_of_ref": round(top8_all_d_sf / ref_d_sf, 4) if abs(ref_d_sf) > 1e-9 else None,
        "top8_no_early_d_said_first": round(top8_no_early_d_sf, 5),
        "top8_no_early_frac_of_ref": round(top8_no_early_d_sf / ref_d_sf, 4) if abs(ref_d_sf) > 1e-9 else None,
        "rand4_max_d_said_first": round(r4_max, 5),
        "rand8_max_d_said_first": round(r8_max, 5),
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


def mode_self_test() -> None:
    assert decide_which_heads_verdict(0.50, 0.30, 0.35, 0.10, [0.05]*5, [0.08]*5)["label"] == "EARLY_GROUP_CARRIES_IT"
    assert decide_which_heads_verdict(0.50, 0.05, 0.30, 0.28, [0.05]*5, [0.08]*5)["label"] == "A_FEW_OTHER_HEADS"
    assert decide_which_heads_verdict(0.50, 0.02, 0.10, 0.08, [0.02]*5, [0.05]*5)["label"] == "SPREAD_OUT"
    assert decide_which_heads_verdict(0.05, 0.04, 0.04, 0.04, [0.01]*5, [0.01]*5)["label"] == "UNTESTABLE"
    assert decide_which_heads_verdict(-0.10, 0.0, 0.0, 0.0, [0.0]*5, [0.0]*5)["label"] == "WORSE"
    assert decide_which_heads_verdict(0.50, 0.15, 0.20, 0.18, [0.02]*5, [0.05]*5)["label"] == "MIXED"
    print(json.dumps({"status": "SELF_TEST_PASS", "script_sha256": sha256_file(Path(__file__).resolve())}))


def mode_run(args: argparse.Namespace) -> None:
    t0 = time.time()
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    script_sha = sha256_file(Path(__file__).resolve())
    snap = Path(args.hf_hub) / "models--Qwen--Qwen3-0.6B-Base" / "snapshots" / REV_Q06
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    d10_tids = [int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    d10_set = set(d10_tids)

    s2a = gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=160)
    lk2_f = rt_mod.base_mod.generate_lookup_dataset(seed=bnd_mod.SEED_LOOKUP_2A_FRESH, n_per_cell=160)

    def _prep(rows: list[dict[str, Any]]) -> dict[str, Any]:
        ids, pn, pf, vn, vf = [], [], [], [], []
        for x in rows:
            p = x["prompt"]
            seq = tok.encode(p, add_special_tokens=True)
            sn = x["spans"][x["k_ans"]]; sf = x["spans"][x["stale_stmt_idxs"][0]]
            p_n = sup_mod.locate_span_tok(tok, p, sn["val_s"], sn["val_e"], True)
            p_f = sup_mod.locate_span_tok(tok, p, sf["val_s"], sf["val_e"], True)
            an, af = int(x["ans_val"]), int(x["stale_vals"][0])
            assert seq[p_n] == d10_tids[an] and seq[p_f] == d10_tids[af]
            ids.append(seq); pn.append(p_n); pf.append(p_f); vn.append(an); vf.append(af)
        return {"ids": ids, "pn": np.array(pn), "pf": np.array(pf), "vn": np.array(vn), "vf": np.array(vf)}

    py_fit = _prep([x for x in lk2_f if x["layout"] == "python_assign" and not x["is_recent"]])
    pr_disc = _prep([x for x in s2a if x["layout"] == "prose_ledger" and not x["is_recent"]])
    pr_conf = _prep([x for x in lk2_f if x["layout"] == "prose_ledger" and not x["is_recent"]])
    py_s2a = _prep([x for x in s2a if x["layout"] == "python_assign" and not x["is_recent"]])

    model, lm, layers, norm, lm_head, _ = gc_mod.load_base_model(snap, "qwen3")
    model.eval()
    for li, lay in enumerate(layers):
        lay.self_attn.config._attn_implementation = "eager" if li == 19 else "sdpa"
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    W_lm_f = W_lm.float()

    # Startup exact bf16 parity
    with torch.inference_mode():
        pi, pa, pl = make_right_padded(pr_disc["ids"][:2], pad_id, dev)
        rl = model(input_ids=pi, attention_mask=pa, use_cache=False).logits[torch.arange(2, device=dev), pl, :]
        hl = lm(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state[torch.arange(2, device=dev), pl, :]
        par_bf16 = float((F.linear(hl, W_lm).float() - rl.float()).abs().max().item())
        assert par_bf16 < 1e-3, f"Parity fail: {par_bf16}"
    print(f"[STARTUP PARITY OK] bf16_max={par_bf16:.6f}", flush=True)

    # Capture mean head pre-o_proj vectors at t_read on py_fit (held-out) and py_s2a (companion)
    def capture_mean_z(dat: dict[str, Any]) -> dict[int, Any]:
        N = len(dat["ids"])
        sums = {li: torch.zeros((N_HEADS, HEAD_DIM), dtype=torch.float64, device=dev) for li in BAND_LAYERS}
        cur_l: Any = None
        hks = []
        for li in BAND_LAYERS:
            def _mk(lii: int):
                def _pre(_m, args):
                    z = args[0]; bar = torch.arange(z.shape[0], device=z.device)
                    sums[lii] += z[bar, cur_l, :].view(z.shape[0], N_HEADS, HEAD_DIM).double().sum(dim=0)
                return _pre
            hks.append(layers[li].self_attn.o_proj.register_forward_pre_hook(_mk(li)))
        try:
            with torch.inference_mode():
                for b0 in range(0, N, 32):
                    inp, am, last = make_right_padded(dat["ids"][b0:b0+32], pad_id, dev)
                    cur_l = last
                    _ = lm(input_ids=inp, attention_mask=am, use_cache=False)
        finally:
            for hk in hks:
                hk.remove()
        return {li: (sums[li] / N).to(dtype=W_lm.dtype) for li in BAND_LAYERS}

    mu_py_fit = capture_mean_z(py_fit)
    mu_py_s2a = capture_mean_z(py_s2a)

    # Pre-pad batches once for fast evaluation
    def prep_batches(dat: dict[str, Any], bs: int = 32) -> list[tuple[Any, Any, Any, Any, Any, np.ndarray, np.ndarray]]:
        out = []
        N = len(dat["ids"])
        for b0 in range(0, N, bs):
            b1 = min(N, b0 + bs)
            inp, am, last = make_right_padded(dat["ids"][b0:b1], pad_id, dev)
            pn = torch.tensor(dat["pn"][b0:b1], dtype=torch.long, device=dev)
            pf = torch.tensor(dat["pf"][b0:b1], dtype=torch.long, device=dev)
            out.append((inp, am, last, pn, pf, dat["vn"][b0:b1], dat["vf"][b0:b1]))
        return out

    b_disc = prep_batches(pr_disc, bs=32)
    b_conf = prep_batches(pr_conf, bs=32)

    def eval_patch(batches: list[Any], mu_z: dict[int, Any], patch_heads: list[tuple[int, int]]) -> dict[str, float]:
        by_l: dict[int, list[int]] = {}
        for li, hi in patch_heads:
            by_l.setdefault(li, []).append(hi)
        cur_l: Any = None
        hks = []
        for li, hlist in by_l.items():
            mu_l = mu_z[li]
            def _mk(hl: list[int], ml: Any):
                def _pre(_m, args):
                    z = args[0].clone(); bar = torch.arange(z.shape[0], device=z.device)
                    for hh in hl:
                        z[bar, cur_l, hh * HEAD_DIM : (hh + 1) * HEAD_DIM] = ml[hh]
                    return (z,) + args[1:]
                return _pre
            hks.append(layers[li].self_attn.o_proj.register_forward_pre_hook(_mk(hlist, mu_l)))
        a_n_sum = a_f_sum = mg_sum = 0.0
        n_tot = n_sn = n_sf = n_nd = 0
        cur_pn: Any = None; cur_pf: Any = None
        def _att19(_m, _a, ret):
            nonlocal a_n_sum, a_f_sum
            aw = ret[1]; bar = torch.arange(aw.shape[0], device=aw.device)
            pr = aw[bar, 5, cur_l, :].float()  # L19H5
            a_n_sum += float(pr[bar, cur_pn].sum().item())
            a_f_sum += float(pr[bar, cur_pf].sum().item())
        hks.append(layers[19].self_attn.register_forward_hook(_att19))
        try:
            with torch.inference_mode():
                for inp, am, last, pn, pf, vn, vf in batches:
                    cur_l = last; cur_pn = pn; cur_pf = pf
                    B = inp.shape[0]
                    hr = lm(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state[torch.arange(B, device=dev), last, :].float()
                    lg = hr @ W_lm_f.T
                    top1 = lg.argmax(dim=-1).cpu().numpy()
                    lg_c = lg[:, d10_tids].cpu().numpy()
                    for bi in range(B):
                        pt = int(top1[bi])
                        if pt == d10_tids[vn[bi]]:
                            n_sn += 1
                        elif pt == d10_tids[vf[bi]]:
                            n_sf += 1
                        elif pt not in d10_set:
                            n_nd += 1
                        mg_sum += float(lg_c[bi, vf[bi]] - lg_c[bi, vn[bi]])
                    n_tot += B
        finally:
            for hk in hks:
                hk.remove()
        return {
            "said_first": round(n_sf / n_tot, 5),
            "said_newest": round(n_sn / n_tot, 5),
            "said_other": round((n_tot - n_sn - n_sf - n_nd) / n_tot, 5),
            "non_digit": round(n_nd / n_tot, 5),
            "margin_first_minus_newest": round(mg_sum / n_tot, 5),
            "L19H5_att_first": round(a_f_sum / n_tot, 5),
            "L19H5_att_newest": round(a_n_sum / n_tot, 5),
        }

    def _diff(r: dict[str, float], b: dict[str, float]) -> dict[str, float]:
        return {
            **r,
            "d_said_first": round(r["said_first"] - b["said_first"], 5),
            "d_said_newest": round(r["said_newest"] - b["said_newest"], 5),
            "d_margin": round(r["margin_first_minus_newest"] - b["margin_first_minus_newest"], 5),
            "d_L19H5_att_first": round(r["L19H5_att_first"] - b["L19H5_att_first"], 5),
            "d_L19H5_att_newest": round(r["L19H5_att_newest"] - b["L19H5_att_newest"], 5),
        }

    all_176 = [(li, hi) for li in BAND_LAYERS for hi in range(N_HEADS)]
    base_d = eval_patch(b_disc, mu_py_fit, [])
    base_c = eval_patch(b_conf, mu_py_fit, [])
    ref_d = _diff(eval_patch(b_disc, mu_py_fit, all_176), base_d)
    ref_c = _diff(eval_patch(b_conf, mu_py_fit, all_176), base_c)
    ref_d_s2a = _diff(eval_patch(b_disc, mu_py_s2a, all_176), base_d)
    print(f"[BASE] disc sf={base_d['said_first']:.4f} sn={base_d['said_newest']:.4f} H5={base_d['L19H5_att_first']:.4f}/{base_d['L19H5_att_newest']:.4f}", flush=True)
    print(f"[REF all L8-18] disc d_sf={ref_d['d_said_first']:+.4f} d_mg={ref_d['d_margin']:+.3f} d_H5f={ref_d['d_L19H5_att_first']:+.4f} | conf d_sf={ref_c['d_said_first']:+.4f} | s2a_mu d_sf={ref_d_s2a['d_said_first']:+.4f}", flush=True)

    # Scan all 176 solo heads on discovery s2a:prose_ledger_nr (using held-out mu_py_fit)
    solo_rows = []
    for li, hi in all_176:
        rd = _diff(eval_patch(b_disc, mu_py_fit, [(li, hi)]), base_d)
        solo_rows.append({"head": f"L{li}H{hi}", "layer": li, "h": hi, "in_early_group": (li, hi) in EARLY_GROUP, **rd})

    solo_by_sf = sorted(solo_rows, key=lambda r: (r["d_said_first"], r["d_margin"]), reverse=True)
    solo_by_mg = sorted(solo_rows, key=lambda r: r["d_margin"], reverse=True)
    solo_by_h5 = sorted(solo_rows, key=lambda r: r["d_L19H5_att_first"], reverse=True)

    print("[TOP-10 by d_sf]:", [(r["head"], r["d_said_first"], r["d_margin"], r["d_L19H5_att_first"]) for r in solo_by_sf[:10]], flush=True)
    print("[TOP-10 by d_mg]:", [(r["head"], r["d_said_first"], r["d_margin"], r["d_L19H5_att_first"]) for r in solo_by_mg[:10]], flush=True)
    print("[TOP-10 by d_H5]:", [(r["head"], r["d_said_first"], r["d_margin"], r["d_L19H5_att_first"]) for r in solo_by_h5[:10]], flush=True)

    early_set = set(EARLY_GROUP)
    top4_sf = [(r["layer"], r["h"]) for r in solo_by_sf[:4]]
    top8_sf = [(r["layer"], r["h"]) for r in solo_by_sf[:8]]
    top4_no_e = [(r["layer"], r["h"]) for r in solo_by_sf if not r["in_early_group"]][:4]
    top8_no_e = [(r["layer"], r["h"]) for r in solo_by_sf if not r["in_early_group"]][:8]
    top4_mg = [(r["layer"], r["h"]) for r in solo_by_mg[:4]]
    top8_mg = [(r["layer"], r["h"]) for r in solo_by_mg[:8]]
    top8_mg_no_e = [(r["layer"], r["h"]) for r in solo_by_mg if not r["in_early_group"]][:8]
    top8_h5 = [(r["layer"], r["h"]) for r in solo_by_h5[:8]]

    rng = random.Random(SEED_WHICH_HEADS)
    rand4 = [sorted(rng.sample(all_176, 4)) for _ in range(5)]
    rand8 = [sorted(rng.sample(all_176, 8)) for _ in range(5)]

    group_defs: dict[str, list[tuple[int, int]]] = {
        "ref_all_L8_L18": all_176,
        "early_group": list(EARLY_GROUP),
        "top4_by_sf": top4_sf,
        "top8_by_sf": top8_sf,
        "top4_no_early_by_sf": top4_no_e,
        "top8_no_early_by_sf": top8_no_e,
        "top4_by_margin": top4_mg,
        "top8_by_margin": top8_mg,
        "top8_no_early_by_margin": top8_mg_no_e,
        "top8_by_L19H5_att": top8_h5,
        **{f"rand4_{i}": rand4[i] for i in range(5)},
        **{f"rand8_{i}": rand8[i] for i in range(5)},
    }

    grp_disc = {}
    grp_conf = {}
    grp_disc_s2a = {}
    for gnm, ghs in group_defs.items():
        grp_disc[gnm] = {"n_heads": len(ghs), "heads": fmt_h(ghs) if len(ghs) <= 16 else ["ALL_176_L8_L18"], **_diff(eval_patch(b_disc, mu_py_fit, ghs), base_d)}
        grp_conf[gnm] = {"n_heads": len(ghs), **_diff(eval_patch(b_conf, mu_py_fit, ghs), base_c)}
        if gnm in ("ref_all_L8_L18", "early_group", "top4_by_sf", "top8_by_sf", "top8_no_early_by_sf", "top8_by_margin"):
            grp_disc_s2a[gnm] = _diff(eval_patch(b_disc, mu_py_s2a, ghs), base_d)
        if not gnm.startswith("rand"):
            print(f"  [{gnm:24s}] disc d_sf={grp_disc[gnm]['d_said_first']:+.4f} d_mg={grp_disc[gnm]['d_margin']:+.3f} d_H5={grp_disc[gnm]['d_L19H5_att_first']:+.4f} | conf d_sf={grp_conf[gnm]['d_said_first']:+.4f}", flush=True)

    verdicts = {}
    for split_nm, gd in (("disc_s2a_by_sf", grp_disc), ("conf_lk2_by_sf", grp_conf)):
        verdicts[split_nm] = decide_which_heads_verdict(
            gd["ref_all_L8_L18"]["d_said_first"],
            gd["early_group"]["d_said_first"],
            gd["top8_by_sf"]["d_said_first"],
            gd["top8_no_early_by_sf"]["d_said_first"],
            [gd[f"rand4_{i}"]["d_said_first"] for i in range(5)],
            [gd[f"rand8_{i}"]["d_said_first"] for i in range(5)],
        )
    for split_nm, gd in (("disc_s2a_by_margin", grp_disc), ("conf_lk2_by_margin", grp_conf)):
        verdicts[split_nm] = decide_which_heads_verdict(
            gd["ref_all_L8_L18"]["d_said_first"],
            gd["early_group"]["d_said_first"],
            gd["top8_by_margin"]["d_said_first"],
            gd["top8_no_early_by_margin"]["d_said_first"],
            [gd[f"rand4_{i}"]["d_said_first"] for i in range(5)],
            [gd[f"rand8_{i}"]["d_said_first"] for i in range(5)],
        )
    print(f"  >>> VERDICTS: { {k: v['label'] for k, v in verdicts.items()} }", flush=True)

    del model, lm, layers, norm, lm_head, W_lm, W_lm_f
    gc.collect()
    torch.cuda.empty_cache()

    rep = {
        "status": "OK",
        "experiment": "WHICH_HEADS_CARRY_THE_WORDING_SIGNAL",
        "authority_ref": "Author Note 2026-12-06 ~21:05 PT Item 4.",
        "model": f"Qwen/Qwen3-0.6B-Base@{REV_Q06}",
        "fp32_readout_note": FP32_NOTE,
        "self_repair_note": SELF_REPAIR_NOTE,
        "open_book_disclaimer": "OPEN-BOOK SCORES ONLY. Exploratory, zero paper/ edits.",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "startup_bf16_parity_max_abs_diff": round(par_bf16, 6),
        "seed_rand_sets": SEED_WHICH_HEADS,
        "early_group": fmt_h(EARLY_GROUP),
        "primary_verdict": verdicts["conf_lk2_by_sf"],
        "verdicts": verdicts,
        "base_disc_s2a_pr_nr": base_d,
        "base_conf_lk2_pr_nr": base_c,
        "groups_disc_s2a_mu_heldout": grp_disc,
        "groups_conf_lk2_mu_heldout": grp_conf,
        "groups_disc_s2a_mu_s2a_companion": grp_disc_s2a,
        "solo_top20_by_sf": solo_by_sf[:20],
        "solo_top20_by_margin": solo_by_mg[:20],
        "solo_early_group_rows": [r for r in solo_rows if r["in_early_group"]],
        "solo_all_176": solo_rows,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    Path(args.out).write_text(json.dumps(rep, indent=2) + "\n")
    print(f"[WROTE] {Path(args.out).name} sha={sha256_file(Path(args.out))} ({rep['elapsed_sec']}s)", flush=True)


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
